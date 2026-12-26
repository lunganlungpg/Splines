"""Mathematical properties, and agreement with SciPy where it has the same method."""

import numpy as np
import pytest
from scipy import interpolate as si

import splinelab as sl
from splinelab.basis import clamped_knots
from splinelab.curves import circle

X = np.linspace(0, 10, 201)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 10, 80))
    return x, np.sin(x) + 0.3 * rng.standard_normal(80)


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
def test_basis_partition_of_unity_support_and_scipy(degree):
    t = sl.uniform_knots(0, 10, 7, degree)
    B = sl.bspline_basis(X, t, degree)
    assert B.shape[1] == 7 + degree
    assert np.allclose(B.sum(1), 1)
    assert B.min() >= 0
    assert ((B > 0).sum(1) <= degree + 1).all()
    inside = X < 10
    assert np.allclose(B[inside], si.BSpline.design_matrix(X[inside], t, degree).toarray())


def test_nonuniform_basis_and_derivatives():
    t = clamped_knots([1, 2.5, 6], 0, 10)
    a = np.random.default_rng(0).standard_normal(len(t) - 4)
    ref = si.BSpline(t, a, 3)
    for d in range(3):
        assert np.allclose(sl.bspline_basis(X, t, 3, d) @ a, ref(X, nu=d))


def test_interpolators_match_scipy_and_pass_through_points():
    x = np.array([0.0, 1, 2.5, 4, 5, 7, 10])
    y = np.array([0.0, 0.2, 0.3, 3, 3.1, 3.1, 4])
    assert np.allclose(sl.natural_cubic(x, y, X), si.CubicSpline(x, y, bc_type="natural")(X))
    assert np.allclose(sl.pchip(x, y, X), si.PchipInterpolator(x, y)(X))
    for f in (sl.linear, sl.natural_cubic, sl.pchip, sl.catmull_rom):
        assert np.allclose(f(x, y, x), y)
    assert (np.diff(sl.pchip(x, y, X)) >= -1e-12).all()
    assert (np.diff(sl.natural_cubic(x, y, X)) < 0).any()


def test_natural_cubic_minimises_roughness():
    x, y = np.arange(6.0), np.array([0.0, 2, 1, 3, 0, 1])
    g = np.linspace(0, 5, 5001)

    def rough(f):
        return (np.gradient(np.gradient(f, g), g)[5:-5] ** 2).sum()

    assert rough(sl.natural_cubic(x, y, g)) < rough(si.CubicSpline(x, y)(g))


def test_smoothing_spline_matches_scipy(data):
    x, y = data
    fit = sl.SmoothingSpline(lam=0.5).fit(x, y)
    assert np.allclose(fit.predict(X[5:-5]), si.make_smoothing_spline(x, y, lam=0.5)(X[5:-5]),
                       atol=1e-6)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_pspline_limits(data, order):
    x, y = data
    # strong smoothing gives the polynomial of degree order - 1
    fit = sl.PSpline(order=order, lam=1e9).fit(x, y)
    assert np.allclose(fit.predict(x), np.polyval(np.polyfit(x, y, order - 1), x), atol=1e-3)
    assert fit.edf == pytest.approx(order, abs=1e-3)
    # weak smoothing approaches the unpenalised fit
    loose = sl.PSpline(segments=6, order=order, lam=1e-6).fit(x, y)
    B = sl.bspline_basis(x, loose.knots)
    ls = B @ np.linalg.lstsq(B, y, rcond=None)[0]
    assert np.allclose(loose.predict(x), ls, atol=1e-3)


def test_pspline_conserves_moments(data):
    x, y = data
    f = sl.PSpline(order=2, lam=10).fit(x, y).predict(x)
    assert f.sum() == pytest.approx(y.sum(), rel=1e-6)
    assert x @ f == pytest.approx(x @ y, rel=1e-6)


def test_reml_criterion_equals_mixed_model_likelihood(data):
    """-2 log REML differences agree with a direct evaluation of the mixed model."""
    x, y = data
    p = sl.PSpline(segments=8).fit(x, y)
    B, D = sl.bspline_basis(x, p.knots), sl.difference_matrix(11, 2)
    Z, F = B @ D.T @ np.linalg.inv(D @ D.T), np.column_stack([np.ones(80), x])

    def direct(lam):
        V = np.eye(80) + Z @ Z.T / lam
        Vi = np.linalg.inv(V)
        M = F.T @ Vi @ F
        P = Vi - Vi @ F @ np.linalg.solve(M, F.T @ Vi)
        return np.linalg.slogdet(V)[1] + np.linalg.slogdet(M)[1] + 78 * np.log(y @ P @ y)

    for a, b in [(0.1, 1), (1, 50)]:
        assert p.criterion(a, "reml") - p.criterion(b, "reml") == pytest.approx(
            direct(a) - direct(b), rel=1e-4)


def test_monotone_fit_increases():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 60)
    y = 1 / (1 + np.exp(-(x - 5))) + 0.1 * rng.standard_normal(60)
    f = sl.monotone_pspline(x, y, lam=0.01).predict(X)
    assert np.diff(f).min() > -1e-4
    assert np.diff(sl.PSpline(lam=0.01).fit(x, y).predict(X)).min() < -1e-3


def test_surfaces(rng=np.random.default_rng(5)):
    P = rng.uniform(0, 1, (60, 2))
    z = np.sin(4 * P[:, 0]) + P[:, 1] ** 2
    exact = sl.ThinPlateSpline(lam=0).fit(P, z)
    assert np.allclose(exact.predict(P), z, atol=1e-6)
    ref = si.RBFInterpolator(P, z, kernel="thin_plate_spline")
    Q = rng.uniform(0.1, 0.9, (20, 2))
    assert np.allclose(exact.predict(Q), ref(Q), atol=1e-6)
    plane = 1 + 2 * P[:, 0] - P[:, 1]
    assert np.allclose(sl.TensorPSpline((4, 4)).fit(*P.T, plane).predict(*Q.T),
                       1 + 2 * Q[:, 0] - Q[:, 1], atol=1e-3)


def test_curves():
    P = np.array([[0, 0], [1, 2], [3, 3], [4, 0.0]])
    t = np.linspace(0, 1, 50)
    # a cubic B-spline curve with four control points is the Bezier curve
    assert np.allclose(sl.bezier(P, t), sl.bspline_curve(P, t))
    ring, _ = circle()
    assert np.allclose((ring**2).sum(1), 1)


INTERPOLATORS = [sl.linear, sl.catmull_rom, sl.pchip, sl.natural_cubic]


@pytest.mark.parametrize("f", INTERPOLATORS)
def test_interpolation_does_not_depend_on_the_order_of_the_points(f):
    x = np.array([0.0, 1, 2.5, 4, 5, 7, 10])
    y = np.array([0.0, 2, 1, 3, 3.1, -1, 4])
    mixed = np.random.default_rng(2).permutation(7)
    assert np.allclose(f(x[mixed], y[mixed], X), f(x, y, X))
    assert np.allclose(f(list(x), list(y), list(X)), f(x, y, X))
    assert np.allclose(f([4, 0], [8, 0], [1, 3]), [2, 6])  # two points: a straight line


@pytest.mark.parametrize("f", INTERPOLATORS)
def test_interpolation_refuses_repeated_and_missing_values(f):
    with pytest.raises(ValueError, match="distinct"):
        f([0, 1, 1, 2], [0, 1, 2, 3], [0.5])
    with pytest.raises(ValueError, match="missing"):
        f([0, 1, 2], [0, np.nan, 3], [0.5])


@pytest.mark.parametrize("order", [1, 2, 3])
def test_pspline_outside_the_data_equals_a_fit_with_wider_limits(data, order):
    x, y = data
    x = np.r_[0.0, x[1:-1], 10.0]
    wide = sl.PSpline(28, order=order, lam=3.0, limits=(-2, 12)).fit(x, y)
    fit = sl.PSpline(20, order=order, lam=3.0).fit(x, y)
    new = np.linspace(-2, 12, 60)
    f, se = fit.predict(new, se=True)
    assert np.allclose(f, wide.predict(new), atol=1e-5)
    assert np.allclose(se, wide.predict(new, se=True)[1], atol=1e-5)
    assert np.allclose(fit.predict(new, 1), wide.predict(new, 1), atol=1e-5)
    with pytest.raises(ValueError, match="units"):
        fit.predict([1e6])


def test_other_fits_go_on_as_straight_lines_outside_the_data():
    x = np.linspace(0, 10, 60)
    y = 4000 + 100 * x
    r = sl.RegressionSpline().fit(x, y)
    new = np.array([-3, -0.01, 5, 10.01, 14])
    assert np.allclose(r.predict(new), 4000 + 100 * new, atol=1e-4)
    assert np.allclose(r.predict(new, 1), 100, atol=1e-4)
    assert np.allclose(r.predict(new, 2), 0, atol=1e-4)
    P = np.random.default_rng(6).uniform(0, 1, (80, 2))
    s = sl.TensorPSpline((4, 4)).fit(*P.T, 4000 + 100 * P[:, 0] - 50 * P[:, 1])
    assert np.allclose(s.predict([-0.2, 1.3], [0.5, 1.1]), [3955, 4075], atol=0.1)


def test_monotone_fit_reports_its_own_error():
    """An increasing curve through falling data is flat: one parameter, large residuals."""
    x = np.linspace(0, 10, 80)
    y = -100 * x + 30 * np.random.default_rng(0).standard_normal(80)
    fit = sl.monotone_pspline(x, y)
    f, se = fit.predict([1, 5, 9], se=True)
    assert np.allclose(f, y.mean(), atol=0.5)
    assert fit.edf == pytest.approx(1, abs=0.01)
    assert fit.sigma2 == pytest.approx(y.var(ddof=1), rel=0.01)
    assert np.allclose(se, y.std(ddof=1) / np.sqrt(80), rtol=0.05)


def test_monotone_fit_decreasing_and_automatic_smoothing():
    x = np.linspace(0, 10, 60)
    y = np.exp(-x / 3) + 0.05 * np.random.default_rng(3).standard_normal(60)
    down = sl.monotone_pspline(x, y, lam="reml", decreasing=True)
    up = sl.monotone_pspline(x, -y, lam="reml")
    assert np.diff(down.predict(X)).max() < 1e-4
    assert np.allclose(down.predict(X), -up.predict(X))
    assert np.abs(down.predict(X) - np.exp(-X / 3)).max() < 0.05
