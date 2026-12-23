# Splines

[![tests](https://github.com/lunganlungpg/Splines/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/Splines/actions/workflows/tests.yml)

What splines are, how they work, which types exist and where to use them, with a small Python package that builds every one of them from its definition.

![Regression splines with 1, 6 and 25 knots, and P-splines with strong, chosen and weak smoothing](figures/knots_or_penalty.svg)

*The same simulated data six times. Top: a B-spline fit depends on the number of knots. Bottom: a P-spline has many knots and depends on one smoothing parameter, which the data can choose.*

## In short

- A **spline** is a curve of polynomial pieces that join smoothly at points called knots.
- **B-splines** (B for basis) are small humps. Any spline is a weighted sum of them.
- **P-splines** (P for penalised) use many B-splines and a penalty that keeps neighbouring weights similar. One number sets how smooth the curve is.

| you have | use |
| --- | --- |
| exact values, smooth process | natural cubic spline |
| exact values, no overshoot allowed | PCHIP |
| noisy data | P-spline or smoothing spline |
| noisy data, known change points | regression spline with knots there |
| a curve that must increase | monotone P-spline |
| rows and columns of a field | tensor-product P-spline |
| scattered map points | thin-plate spline |
| a shape to draw | Bézier, B-spline curve or NURBS |

## Read

- **[Guide](docs/guide.md)**: theory, B-splines, P-splines, all types, applications, a decision chart, and when not to use a spline
- **[Interactive page](docs/index.html)**: drag coefficients, change the smoothing, compare interpolation methods. It is a single file; download it and open it in a browser.

## Use the code

Python 3.11 or later.

```bash
git clone https://github.com/lunganlungpg/Splines.git
cd Splines
pip install -e .
```

```python
import numpy as np
from splinelab import PSpline

rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0, 10, 80))
y = np.sin(x) + 0.3 * rng.standard_normal(80)

fit = PSpline(segments=25, order=2, lam="reml").fit(x, y)
grid = np.linspace(0.1, 9.9, 200)
curve, se = fit.predict(grid, se=True)
slope = fit.predict(grid, derivative=1)
print(f"lambda = {fit.lam_:.2f}, effective dimension = {fit.edf:.1f}")
```

| module | contents |
| --- | --- |
| [`basis.py`](src/splinelab/basis.py) | B-splines by the Cox–de Boor recursion, derivatives, differences |
| [`interpolate.py`](src/splinelab/interpolate.py) | linear, natural cubic, Catmull-Rom, PCHIP |
| [`smooth.py`](src/splinelab/smooth.py) | regression, smoothing, P- and monotone splines; GCV and REML |
| [`surface.py`](src/splinelab/surface.py) | tensor-product P-splines, thin-plate splines |
| [`curves.py`](src/splinelab/curves.py) | Bézier, B-spline curves, NURBS |

The code is meant for learning. The tests compare it with SciPy where SciPy has the same method, and check properties such as these: B-splines sum to one, a very large penalty gives a polynomial, and REML equals the likelihood of the matching mixed model.

## Reproduce

```bash
pip install -r requirements.txt && pip install -e ".[dev]"
python scripts/simulation.py      # comparison of methods, about a minute
python scripts/make_figures.py
pytest
```

All data are simulated, with fixed seeds.

## Citation and licence

Cite with [`CITATION.cff`](CITATION.cff). Released under the [MIT licence](LICENSE).
