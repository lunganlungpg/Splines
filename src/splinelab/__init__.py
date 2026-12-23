"""Splines from first principles: B-splines, P-splines, interpolation and curves."""

from .basis import bspline_basis, difference_matrix, uniform_knots
from .curves import bezier, bspline_curve, nurbs_curve
from .interpolate import catmull_rom, linear, natural_cubic, pchip
from .smooth import PSpline, RegressionSpline, SmoothingSpline, monotone_pspline
from .surface import TensorPSpline, ThinPlateSpline

__version__ = "0.1.0"
__all__ = ["bspline_basis", "difference_matrix", "uniform_knots", "bezier", "bspline_curve",
           "nurbs_curve", "catmull_rom", "linear", "natural_cubic", "pchip", "PSpline",
           "RegressionSpline", "SmoothingSpline", "monotone_pspline", "TensorPSpline",
           "ThinPlateSpline"]
