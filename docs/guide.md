# A guide to splines

1. [What a spline is](#1-what-a-spline-is)
2. [How a spline works](#2-how-a-spline-works)
3. [B-splines](#3-b-splines)
4. [P-splines](#4-p-splines)
5. [Types of splines](#5-types-of-splines)
6. [Applications](#6-applications)
7. [Which spline to use](#7-which-spline-to-use)
8. [When not to use a spline](#8-when-not-to-use-a-spline)
9. [How the methods compare](#9-how-the-methods-compare)
10. [Software](#10-software)

All data in this guide are simulated.

## 1. What a spline is

A **spline** is a curve made of polynomial pieces that join smoothly. The points where the pieces join are called **knots**. The name comes from the thin flexible strip that draughtsmen bent around pins to draw smooth curves.

Why not one polynomial for the whole curve? Because every coefficient of a polynomial affects the curve everywhere. To follow a bend in one place, a polynomial of high degree starts to swing in another.

![One polynomial of degree 10 swings between the points; a cubic spline does not](../figures/why_splines.svg)

*Runge's example. Both curves pass through the same 11 points.*

## 2. How a spline works

A spline of degree $`p`$ with knots $`\kappa_1 < \dots < \kappa_K`$ is a polynomial of degree $`p`$ in each interval. At each simple knot, the pieces agree in value and in their first $`p-1`$ derivatives. For the usual cubic spline this means:

- the curve has no gaps (values agree);
- it has no corners (slopes agree);
- its curvature does not jump (second derivatives agree).

![Curve, slope and second derivative of three piecewise curves](../figures/continuity.svg)

*A linear spline has corners, so its slope jumps. The Catmull-Rom curve has a continuous slope but its second derivative jumps. In the cubic spline, only the third derivative jumps, which the eye does not notice.*

Each cubic piece has 4 coefficients and each knot takes away 3 of them. With $`K`$ interior knots, $`4(K+1) - 3K = K + 4`$ free coefficients remain. In general a spline has

```math
K + p + 1
```

free coefficients, so fitting one is an ordinary linear regression once suitable columns are written down. The oldest choice is the **truncated power basis**

```math
f(x) = \beta_0 + \beta_1 x + \dots + \beta_p x^p + \sum_{k=1}^{K} b_k \, (x - \kappa_k)_+^p , \qquad (u)_+ = \max(u, 0),
```

in which each knot adds one term that is zero to its left. It is easy to understand but numerically poor, because its columns are nearly collinear. B-splines describe the same curves with a better basis.

## 3. B-splines

### 3.1 Idea

"B" stands for **basis**. A B-spline is a small hump that is zero except on a few neighbouring intervals. A curve is a weighted sum of such humps:

```math
f(x) = \sum_{j=1}^{m} a_j B_j(x) .
```

![Scaled B-splines add up to the fitted curve](../figures/building_a_curve.svg)

### 3.2 Construction

B-splines are built from the knots $`t_1 \le t_2 \le \dots`$ by the Cox–de Boor recursion. Degree 0 is a step on one interval:

```math
B_{j,0}(x) = 1 \ \text{ if } \ t_j \le x < t_{j+1}, \quad 0 \ \text{ otherwise.}
```

Each further degree blends two neighbours:

```math
B_{j,p}(x) = \frac{x - t_j}{t_{j+p} - t_j}\, B_{j,p-1}(x) + \frac{t_{j+p+1} - x}{t_{j+p+1} - t_{j+1}}\, B_{j+1,p-1}(x) .
```

![B-splines of degree 0 to 3](../figures/bspline_basis.svg)

This is what [`bspline_basis`](../src/splinelab/basis.py) does.

### 3.3 Properties

| property | consequence |
| --- | --- |
| zero outside $`p + 1`$ intervals | changing one coefficient changes the curve only locally; matrices are banded, so fitting is fast |
| never negative, and $`\sum_j B_j(x) = 1`$ | the curve stays between the smallest and largest nearby coefficients |
| smooth of order $`p - 1`$ | cubic B-splines give a continuous second derivative |
| derivative is again a B-spline curve | slopes (growth rates) come from the same coefficients |

With equally spaced knots at distance $`h`$, the slope is

```math
f'(x) = \frac{1}{h} \sum_j (a_j - a_{j-1})\, B_{j,p-1}(x) .
```

Differences of neighbouring coefficients therefore measure how steep the curve is, and differences of differences how much it bends. P-splines are built on this fact.

### 3.4 Fitting, and the knot problem

With $`B`$ the matrix of values $`B_j(x_i)`$, least squares gives $`\hat a = (B^\top B)^{-1} B^\top y`$. This is a **regression spline**. The difficulty is the knots: with too few the curve is stiff, with too many it follows the noise (top row below).

![Regression splines need the right number of knots; P-splines need the right penalty](../figures/knots_or_penalty.svg)

## 4. P-splines

### 4.1 Idea

"P" stands for **penalised**. Eilers and Marx (1996) proposed to stop searching for good knots:

1. take **too many** equally spaced B-splines, for example 20 to 40;
2. add a **penalty** on differences between neighbouring coefficients, so that they change gradually.

```math
\min_a \ \underbrace{\lVert y - B a \rVert^2}_{\text{fit to the data}} + \lambda \underbrace{\lVert D_d\, a \rVert^2}_{\text{roughness}}
```

$`D_d`$ forms differences of order $`d`$. For $`d = 2`$ the penalty is $`\sum_j (a_j - 2a_{j-1} + a_{j-2})^2`$. The solution is one linear system:

```math
\hat a = (B^\top B + \lambda D_d^\top D_d)^{-1} B^\top y .
```

One number, $`\lambda`$, now controls smoothness (bottom row of the figure above). The number and position of the knots hardly matter once there are enough.

```mermaid
flowchart LR
  A[Data x, y] --> B[Many equally<br>spaced B-splines]
  B --> C[Difference penalty<br>on coefficients]
  C --> D{Choose lambda}
  D -->|GCV or REML| E[Solve one<br>linear system]
  E --> F[Curve, slope,<br>standard errors]
```

### 4.2 Effective dimension

Not all $`m`$ coefficients are free, because the penalty ties them together. The effective dimension counts how many the fit really uses:

```math
\mathrm{ED} = \mathrm{tr}\left\{ (B^\top B + \lambda D^\top D)^{-1} B^\top B \right\} .
```

It falls from about $`m`$ when $`\lambda`$ is near 0 to $`d`$ when $`\lambda`$ is very large. In that limit the curve is a polynomial of degree $`d - 1`$: a constant, a straight line or a parabola.

### 4.3 Choosing λ

- **Generalised cross-validation** minimises $`\mathrm{GCV} = n\,\mathrm{RSS} / (n - \mathrm{ED})^2`$, an estimate of prediction error.
- **REML** treats the penalised part as random effects. The model is then a mixed model with $`\lambda = \sigma^2_e / \sigma^2_a`$, and $`\lambda`$ comes from the variance components. It fits directly into the mixed models used for field trials.

![Effective dimension, GCV and REML against lambda](../figures/choosing_lambda.svg)

*GCV is often flat near its minimum, so its choice varies more from sample to sample. Both criteria assume independent errors. With autocorrelated errors they undersmooth, and the correlation has to be modelled.*

### 4.4 Order of the penalty

The order $`d`$ decides what the curve does where there are no data: level for $`d=1`$, straight for $`d=2`$, parabolic for $`d=3`$.

![Penalties of order 1, 2 and 3 in a gap and beyond the data](../figures/penalty_order.svg)

### 4.5 B-spline or P-spline?

The two are not rivals. A P-spline *is* a B-spline fit with a penalty.

| | B-spline | P-spline |
| --- | --- | --- |
| what it is | a set of basis functions | a smoothing method that uses them |
| knots | few, positions matter | many, equally spaced, positions do not matter |
| smoothness controlled by | number and place of knots | one parameter $`\lambda`$ |
| estimation | ordinary least squares | penalised least squares or mixed model |
| complexity of the fit | $`m = K + p + 1`$ | effective dimension, between $`d`$ and $`m`$ |
| typical use | interpolation, CAD, known change points | smoothing noisy data |

A **smoothing spline** is the older relative: a knot at every data point and the penalty $`\lambda \int f''(x)^2\,dx`$. O'Sullivan (1986) combined that integral penalty with a smaller B-spline basis. The P-spline replaced the integral with simple differences.

## 5. Types of splines

| type | passes through the points? | smoothness | main feature | code here |
| --- | --- | --- | --- | --- |
| linear | yes | no gaps | simplest, has corners | `linear` |
| natural cubic | yes | $`C^2`$ | least total curvature $`\int f''^2`$ of all interpolants | `natural_cubic` |
| Catmull-Rom (Hermite) | yes | $`C^1`$ | local, slope from neighbours | `catmull_rom` |
| PCHIP | yes | $`C^1`$ | does not overshoot, keeps monotone data monotone | `pchip` |
| regression spline | no | $`C^{p-1}`$ | few knots, least squares | `RegressionSpline` |
| smoothing spline | no | $`C^2`$ | knot at every point, curvature penalty | `SmoothingSpline` |
| P-spline | no | $`C^{p-1}`$ | many B-splines, difference penalty | `PSpline` |
| monotone P-spline | no | $`C^{p-1}`$ | curve must increase (or decrease) | `monotone_pspline` |
| tensor-product P-spline | no | $`C^{p-1}`$ | surface, separate smoothing in each direction | `TensorPSpline` |
| thin-plate spline | optional | smooth | surface from scattered points, same smoothing in all directions | `ThinPlateSpline` |
| Bézier curve | first and last | smooth | shape set by control points, no knots | `bezier` |
| B-spline curve, NURBS | first and last | $`C^{p-1}`$ | local control; NURBS draw exact circles | `bspline_curve`, `nurbs_curve` |

Related types not coded here: Akima splines (local interpolation that resists outliers), tension splines, I-splines (monotone basis) and MARS (knots chosen automatically by a stepwise search).

**Interpolating splines.** Between the points they behave differently. Near a sudden jump, the natural cubic and Catmull-Rom curves produce bumps that are not in the data; PCHIP does not.

![Four interpolation methods on data with a jump](../figures/interpolation.svg)

**Shape constraints.** If theory says the curve cannot fall, the fit can be told so. The monotone P-spline puts a heavy penalty on decreasing steps only.

![A P-spline with and without the constraint to increase](../figures/shape_constraint.svg)

**Design curves.** Here the user moves control points and no data are fitted. Moving one point changes a whole Bézier curve but only part of a B-spline curve. NURBS add weights to the points.

![Bezier, B-spline and NURBS curves](../figures/design_curves.svg)

## 6. Applications

### Agriculture and biology

- **Growth curves.** Canopy cover, height or biomass over time, without assuming a logistic or Gompertz shape. The derivative gives the growth rate and the day of fastest growth.

![P-spline of canopy cover and its derivative](../figures/growth_rate.svg)

- **Spatial trend in field trials.** A two-dimensional P-spline over rows and columns separates soil trend from treatment effects. This is the idea of the SpATS model (Rodríguez-Álvarez et al., 2018). An example in a design study is in the [SpatioTemporal](https://github.com/lunganlungpg/SpatioTemporal) repository, Example 3B.

![Plot yields, two spline surfaces and the true trend](../figures/field_trend.svg)

- **Dose response.** Yield against nitrogen, water or density when the form of the curve is unknown.
- **Longitudinal data.** Mean curves and subject-specific curves in mixed models.

### Statistics

Nonlinear terms in generalised additive models, covariate adjustment in regression, smooth baseline hazards in survival analysis, seasonal terms in time series, density estimation, and functional data analysis.

### Engineering, computing and other fields

| field | use | usual type |
| --- | --- | --- |
| computer-aided design | car bodies, ship hulls, aircraft surfaces | NURBS |
| fonts and vector graphics | letter shapes, drawing tools | Bézier |
| animation and robotics | smooth paths through given positions | Catmull-Rom, cubic, B-spline |
| image processing | resizing, registration and warping | B-spline, thin-plate |
| finance | yield curves | cubic, smoothing |
| meteorology and climate | station data to surfaces | thin-plate |
| chemistry | baselines and noise in spectra | P-spline |
| numerical analysis | tables of functions, differential equations | cubic, B-spline |

## 7. Which spline to use

```mermaid
flowchart TD
  A{What do you have?} -->|Exact values| B{May the curve<br>overshoot?}
  A -->|Noisy data| C{One x or a surface?}
  A -->|A shape to draw| D{Exact circles<br>needed?}
  B -->|Yes| B1[Natural cubic]
  B -->|No| B2[PCHIP]
  C -->|One x| E{Known shape or<br>change points?}
  C -->|Surface| F{Same units in<br>both directions?}
  E -->|Must increase| E1[Monotone P-spline]
  E -->|Known change points| E2[Regression spline,<br>knots there]
  E -->|Neither| E3[P-spline, REML]
  F -->|Rows and columns,<br>different units| F1[Tensor P-spline]
  F -->|Map coordinates| F2[Thin-plate]
  D -->|Yes| D1[NURBS]
  D -->|No| D2[Bezier or B-spline curve]
```

Practical advice for a P-spline:

1. Start with cubic B-splines, a penalty of order 2 and 20 to 40 intervals.
2. Choose $`\lambda`$ by REML. Look at the curve and at the residuals.
3. If ED is close to the number of B-splines, add intervals.
4. For a growth *rate*, use a penalty of order 3, so that the slope is smooth too.
5. Report the basis, the penalty order, how $`\lambda`$ was chosen, and ED.

## 8. When not to use a spline

- **A known law.** If the process is logistic or Michaelis–Menten, fit that model. Its parameters have a meaning; spline coefficients do not.
- **Extrapolation.** Beyond the data a spline follows its penalty, not the process. In this package a P-spline of order 2 goes on as a straight line there, and its standard error grows quickly.
- **Very few points.** With five or six points a straight line or a parabola is easier to defend.
- **Sharp jumps.** A smooth curve blurs them. Put repeated knots at a known jump, or fit the parts separately.
- **Smoothness that varies strongly along x.** One $`\lambda`$ is a compromise. See the next section.

## 9. How the methods compare

Each method was fitted to 200 simulated data sets of 100 points, for three true curves and two noise levels ([`scripts/simulation.py`](../scripts/simulation.py)).

![RMSE of eight methods in six settings](../figures/simulation.svg)

- **The best number of knots changes** with the curve and the noise: 3 for the smooth curve, 30 for the varying one. The wrong choice can more than double the error.
- **P-splines and smoothing splines adapt.** Without any tuning they are best or close to best for the smooth and growth curves.
- **The varying curve shows the limit.** It oscillates fast on the left and slowly on the right. With low noise the smoothing spline (RMSE 0.072), which has a knot at every point, beats the P-spline with 30 intervals (0.092 with GCV, 0.108 with REML).
- **Standard errors.** The 95 % bands of the REML P-spline cover the true curve at 95–96 % of the points for the smooth and growth curves, but only at 89 % (low noise) and 83 % (high noise) for the varying one.

These figures hold for these settings only. All values are in [`simulation.csv`](../results/simulation.csv).

## 10. Software

This package is written for learning and is checked against SciPy. For everyday analysis use established software.

| task | R | Python |
| --- | --- | --- |
| interpolation | `splinefun` | `scipy.interpolate.CubicSpline`, `PchipInterpolator` |
| B-spline basis | `splines::bs`, `ns` | `scipy.interpolate.BSpline`, `patsy` |
| smoothing spline | `smooth.spline` | `scipy.interpolate.make_smoothing_spline` |
| P-splines, additive models | `mgcv::gam` with `bs = "ps"` | `pygam`, `statsmodels` GAM |
| field trials | `SpATS`, `LMMsolver` | |

In R, the P-spline of section 4 is:

```r
library(mgcv)
fit <- gam(y ~ s(x, bs = "ps", k = 28, m = c(2, 2)), method = "REML")
```

## References

- Akima, H. (1970). A new method of interpolation and smooth curve fitting based on local procedures. *Journal of the ACM*, 17, 589–602.
- Catmull, E. and Rom, R. (1974). A class of local interpolating splines. In *Computer Aided Geometric Design*, Academic Press, 317–326.
- Craven, P. and Wahba, G. (1979). Smoothing noisy data with spline functions. *Numerische Mathematik*, 31, 377–403.
- de Boor, C. (2001). *A Practical Guide to Splines*, revised edition. Springer.
- Duchon, J. (1977). Splines minimizing rotation-invariant semi-norms in Sobolev spaces. In *Constructive Theory of Functions of Several Variables*, Springer, 85–100.
- Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11, 89–121.
- Eilers, P. H. C., Marx, B. D. and Durbán, M. (2015). Twenty years of P-splines. *SORT*, 39(2), 149–186.
- Friedman, J. H. (1991). Multivariate adaptive regression splines. *Annals of Statistics*, 19, 1–67.
- Fritsch, F. N. and Carlson, R. E. (1980). Monotone piecewise cubic interpolation. *SIAM Journal on Numerical Analysis*, 17, 238–246.
- Green, P. J. and Silverman, B. W. (1994). *Nonparametric Regression and Generalized Linear Models*. Chapman & Hall.
- O'Sullivan, F. (1986). A statistical perspective on ill-posed inverse problems. *Statistical Science*, 1, 502–518.
- Piegl, L. and Tiller, W. (1997). *The NURBS Book*, 2nd edition. Springer.
- Ramsay, J. O. (1988). Monotone regression splines in action. *Statistical Science*, 3, 425–441.
- Rodríguez-Álvarez, M. X., Boer, M. P., van Eeuwijk, F. A. and Eilers, P. H. C. (2018). Correcting for spatial heterogeneity in plant breeding experiments with P-splines. *Spatial Statistics*, 23, 52–71.
- Wood, S. N. (2017). *Generalized Additive Models: An Introduction with R*, 2nd edition. CRC Press.
