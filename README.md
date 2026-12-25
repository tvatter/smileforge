# smileforge: certified arbitrage-free European volatility surfaces

The smileforge package fits implied-volatility surfaces for European options. Each expiry is a natural cubic spline in normalized moneyness with a few interpretable parameters. A numerical solver proposes the fit. An independent check in exact rational arithmetic then certifies that the surface has no static arbitrage at any strike, from time zero to the last expiry, before the fit is published. The steps after the fit (repair, insertion of slices between the expiries, certificate) apply to any cubic spline with tangent wings: a second fit, convex volatility interpolation (CVI), goes through them too, and so can slices of your own ([Spline families](#spline-families)).

## Model

This is the model of the default fit, LSCW (level, skew, curvature, wings). [CVI options](#cvi-options) describes the other.

Let $k=\log(K/F_T)$, $a_i=\sigma_{\mathrm{ATM},i}\sqrt{T_i}$ (ATM at the forward, $k=0$) and $z=k/a_i$. Each expiry has total variance

$$w_i(k)=T_i\,\sigma_i(k)^2=a_i^2 f_i(z),\qquad f_i(z)=1+\sum_r\beta_{i,r}\,\varphi_r(z).$$

The basis functions $\varphi_r$ are fixed functions of a grid of normalized knots shared by all expiries, one per cell, and the shape parameters $\beta$ weight them. A row of parameters is `[level, skew, curv, put1, call1, ...]`:

- `level` is $a_i$.
- `skew` and `curv` are the central finite differences of $f$ at zero.
- `put*` and `call*` are the successive outward secant slopes of the wings.

So the shape parameters set the slope of $f$ on each cell. The basis functions are natural cubic splines, continued along their tangent lines outside the knots, which smooth the corners; on each cell, $f$ is a cubic whose coefficients are affine in $\beta$.

`Natural(grid).names()` gives the column order. By default `fit_lscw` builds the grid from the quotes with `coverage_grid(quotes)`: knots at 0 and ±0.5, then doubling (±1, ±2, ±4, ...) out to an outer knot on each side that covers the most extreme quoted $z$ of any expiry, rounded up to 2, 3, 4, 6, 8, 12, 16, 24 or 32 (32 is a cap). The knots at ±0.5 follow tight long-dated quotes (SPX) whose curvature lies within $|z|<1$; without them the fit bends the inner cells by moving unquoted outer knots. Any custom grid also works if it increases strictly, contains zero, has at least two knots on each side, and has its two knots nearest zero placed symmetrically.

## Install and run

The package needs Python 3.11 or later, with NumPy and SciPy only:

```sh
pip install git+https://github.com/tvatter/smileforge
```

The CVI fit also needs the solver [Clarabel](https://clarabel.org), an optional extra:

```sh
pip install "smileforge[cvi] @ git+https://github.com/tvatter/smileforge"
```

For development, [uv](https://docs.astral.sh/uv/) installs the locked environment, which includes the test, lint and benchmark tools:

```sh
uv sync                                  # or: make sync (also installs the git hooks)
uv run python -m experiments.demo
uv run pytest                            # or: make test
make replay                              # the regression benchmark
```

The reference measurements in `data/fixtures/replay_measured.json` used Python 3.12.11, NumPy 2.3.5 and SciPy 1.17.0, with timings from one pinned core of an AMD Threadripper 2990WX. `uv.lock` pins those versions on Python 3.12.

```python
from experiments.demo import synthetic
from smileforge import fit, certify

truth, quotes, _ = synthetic("event")
r = fit(quotes)
s = r.surface  # certified, with 4 inserted slices per gap
print(s.family.names(), r.fitted.parameters[0])
print(r.steps, r.repairs, r.iv_rmse, r.within_error, r.max_error_units)
print(s.iv(0.25, [-0.15, 0.0, 0.15]))
print(s.call(0.25, 0.0))  # C / (D_T F_T)
assert certify(s.grid, s.parameters)
print(r.insertion.rejected)  # gaps left on the plain blend, usually none
```

### Two fits

| Function | Fit | Slices |
|---|---|---|
| `fit_lscw(quotes, ...)` | the [Model](#model) above, by a robust Gauss–Newton fit | `Natural` |
| `fit_cvi(quotes, ...)` | convex volatility interpolation, a quadratic program | `Clamped` |

Both repair, insert and certify the same way, and both return a `Result`: the certified `surface`, the `fitted` slices at the expiries, the report of the `insertion`, and the errors of the fitted slices at the quotes. `fit(quotes, model="lscw", **options)` calls one or the other by name (`"lscw"` or `"cvi"`) and passes the options on.

### Input

Each input row is `[T, log(K/F), IV, IV error]`:

- T is a positive year fraction.
- F is the forward for that expiry.
- IV and its error are decimals. An error of 0.001 is 10 IV basis points.

Each observation enters the loss on its own. `fit_cvi` reads such a row as a mid IV with its bid and ask at IV − error and IV + error. It also takes rows `[T, log(K/F), mid IV, bid IV, ask IV]`, with NaN for a side that is not quoted: they keep a bid and an ask that are not symmetric around the mid, and quotes with one side only.

### LSCW options

- `fit_lscw` minimizes a Huber loss on total-variance residuals $(w_i(k)-T\sigma^2)/(2T\sigma\,\delta\sigma)$. The parameters have Gaussian priors, with scales set by `prior_sd` in (log-level, shape) coordinates: 0.15 on the log-level and a weak 3 on the shape parameters by default. By default the fit starts from, and centers the prior on, a flat shape at each expiry's central total variance, interpolated from its quotes at $k=0$; an expiry quoted on one side of the forward only takes instead the central variance rate $w/T$ interpolated in time from the expiries quoted on both sides.
- `roughness_sd` (default 3) adds a prior on the roughness of each smile, $\int f''(z)^2\,dz$ over the knots, divided by twice its square. It is the quantity the natural spline minimizes between its knots, and it lets unquoted outer cells continue the trend of the quoted ones instead of flattening. `roughness_sd=inf` turns it off.
- `grid` defaults to the grid of a `previous`, `start` or `prior_center` surface, so that a sequence of fits keeps one grid, and otherwise to `coverage_grid(quotes)`.
- A matched `previous` surface sets both the starting point and the prior center. To separate the two, pass `start` (numerical initialization only) or `prior_center` (prior only).
- `term_sd` (default 0.35) penalizes differences in shape between adjacent expiries as a random walk in time: the scale between two expiries is `term_sd` times the square root of their gap in years, about 0.1 over a month. Set an entry to `inf` at an event, and expiries on either side of it are no longer smoothed together. Calendar constraints still apply there.
- `slices` (default 4) sets how many slices are inserted between adjacent expiries (see below); `slices=0` returns the fitted expiries only. `r.surface` is the published surface, `r.fitted` the fitted expiries alone and `r.insertion` the report of the insertion (`None` when `slices=0`). A published surface can serve as `previous`, `start` or `prior_center`: its rows at the expiries are used.
- `trace`, a dict (default `None`), records for benchmarks the wall time of each stage (the fit, the insertion, every certificate and every repair) and the parameter rows after the fit, after the repair and as inserted. It changes no result, and nothing it records is certified.
- `project(times, parameters, grid)` certifies a set of supplied parameters, after a local repair if they fail, and returns `(surface, steps)`: a certified surface and the number of repair steps, 0 if the parameters were kept as they are.

### CVI options

`fit_cvi` solves the quadratic program of Deschatres, "Convex volatility interpolation" (Risk, February 2026), written from the paper. The implied variance of each expiry is a cubic B-spline in $z=k/(\sigma^\ast\sqrt{T})$, fitted to the mids by least squares in variance, each quote weighted by its inverse squared bid–ask spread, with a penalty on the total variation of its convexity at the knots. The conditions against arbitrage are constraints of the program, most of them at a finite number of strikes and the density condition linearized; the repair and the certificate then deal with every strike.

- `knots` (default 15) is the number of knots, placed evenly in $\operatorname{asinh}(z)$ out to the outermost quotes with 0 among them, or the knots themselves.
- `anchor` is $\sigma^\ast$, one or one per expiry; by default the central volatility from which `fit_lscw` starts. It is data: the repairs hold it.
- `strikes` (default 20) is the number of strikes of each such constraint, `passes` (default 2) the number of programs solved, the first without the density condition, and `smoothing` (default 0.05) the weight of the penalty. The defaults are the paper's.
- `slices` and `trace` are those of `fit_lscw`; `trace` also records the time of the solver.

A program that the solver does not solve to its tolerance raises `Rejected`, like slices that the repair cannot save.

### Evaluating the surface

- `s.iv(T, k)`, `s.call(T, k)` and `s.otm(T, k)` accept one maturity $0<T\le T_{\text{last}}$ and any number of strikes. `otm` returns the out-of-the-money normalized price (put for $k<0$). It is computed in log space, so it keeps full relative precision in the wings.
- Before the first expiry, total variance scales linearly in time at fixed $k$.
- Between expiries, the surface interpolates normalized calls at fixed $K/F_T$. The weight does not depend on the strike. This is the construction of Gatheral–Jacquier Lemma 5.1 (§5.3), whose weight is linear in the ATM total standard deviation and nearly ATM-consistent; ours makes ATM total variance exactly linear in time, and reduces to theirs at short maturity. The IV accessor inverts the prices numerically.
- When expiries are far apart, that blend is dominated in the wings by the later expiry's price, which inflates the wing implied volatilities between them. Both fits therefore call `insert(s, slices=4)`, which inserts slices in each gap, with $a^2$ linear in time (the ATM total variance for `Natural`, where $f(0)=1$) and the shape linear in time plus the least correction that makes both outward wing slopes linear in time too (so they stay in order), and certifies the new surface. A gap whose inserted slices fail the certificate is repaired, with the fitted slices held fixed, and certified again. It returns `Inserted(surface, expiries, rejected, checks, repairs)`; a gap that still fails keeps the plain blend and is listed in `rejected`, with the failed check in `checks` (`"spacing"` when the gap is too narrow to hold inserted times); `repairs` has one entry per gap.

## Spline families

The steps after a fit work on any slice $w(k)=a^2f(k/a)$ whose shape $f$ is a cubic spline of class $C^1$ in $z=k/a$, continued along its tangent lines beyond its end knots. A *family* (`smileforge.family`) fixes the knots and the basis functions of such shapes, $f=\varphi_0+\sum_r\beta_r\varphi_r$ with $\varphi_0$ equal to 0 or 1, and a row of parameters is `[level, beta_1, ..., beta_size]`; `family.names()` gives the column order.

- `Natural(grid)` is the default: the LSCW basis of the [Model](#model) section, with $\varphi_0=1$. A bare grid means `Natural(grid)` wherever a family is expected, so nothing changes for LSCW surfaces.
- `Clamped(knots)` is the clamped cubic B-spline basis that CVI uses, with each end knot repeated four times and $\varphi_0=0$, on at least four increasing knots. A slice of `fit_cvi`, the implied variance $\sigma^2$ as a B-spline in $z=k/(\sigma^\ast\sqrt{T})$, is the row with level $\sigma^\ast\sqrt{T}$ and CVI's weights divided by $\sigma^{\ast2}$.
- The three operations accept either: `repair(family, rows)` moves rows as little as it can, in the norm `metric`, until they should certify, and returns them with the number of steps; `insert(surface, slices)` places certified slices between the expiries; `certify(family, rows)` proves the rows or raises. `Surface(times, rows, family)` certifies too, and `s.family` is the family of a surface. `fit_lscw`, `project` and `s.grid` are for `Natural` only.
- `build_surface(times, rows, family)` runs the whole sequence on slices fitted by any method. It certifies the slices, and only if they fail repairs them together and certifies them again; then it inserts slices, certifies them, and repairs the gaps that fail in the same way. What certifies is never moved. Both fits end with it.
- `fixed_level=True`, in `build_surface`, `repair` and `insert`, is for a model whose level is data and not a parameter, such as CVI's $\sigma^\ast\sqrt{T}$: a repair then holds the levels and moves the shapes only.
- Any object with the interface of `smileforge.Family` is a family. The certificate first checks that its exact coefficients describe a $C^1$ spline, and rejects it otherwise. It proves the spline of `family.exact()`, while `Surface` evaluates `family.at()`, and nothing checks that the two agree: that is the family's responsibility ([docs/certificate.md](docs/certificate.md), Outside the scope). `Natural` and `Clamped` are consistent.

For example, penalized splines fitted to each expiry on its own, which fail the certificate as they are:

```python
import numpy as np
from experiments.demo import synthetic
from smileforge import Clamped, build_surface

_, quotes, _ = synthetic("event")  # rows [T, k, IV, error]
family = Clamped([-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3])  # knots in z = k / a
roughness = 0.01 * np.diff(np.eye(family.size), 2, axis=0)
times, rows = np.unique(quotes[:, 0]), []
for T in times:
  k, iv = quotes[quotes[:, 0] == T, 1:3].T
  # The level a = sigma_ATM sqrt(T) is data here.
  a = np.interp(0, k, iv) * np.sqrt(T)
  # A P-spline: least squares on the total variance, w(k) = a^2 f(k / a).
  A = np.r_[family.at(k / a)[0], roughness]
  y = np.r_[T * iv**2 / a**2, np.zeros(len(roughness))]
  rows.append([a, *np.linalg.lstsq(A, y, rcond=None)[0]])

r = build_surface(times, rows, family, fixed_level=True)  # or raises Rejected
print(r.repairs, r.insertion.rejected, r.surface.iv(0.3, [-0.1, 0.0, 0.1]))
```

The certificate can still reject the result, and then no surface is published. The repair is local: it closes small violations, such as two smiles that cross a little or a density that dips below zero, but a slice that runs off where there are no quotes may be beyond repair. In this example, knots at ±8 with a tenth of the penalty are enough. Keep the knots near the quotes and penalize what the quotes do not determine.

[docs/certificate.md](docs/certificate.md) says what the certificate proves for any family, including the wing condition $Q_0\ge0$, which a natural spline gets from its end cells and a `Clamped` shape does not.

## Scope of the guarantee

The certificate covers static arbitrage for European options under these assumptions:

- deterministic discounting;
- proportional carry;
- positive forwards.

It holds for every positive strike, from time zero to the last fitted expiry. It concerns the mathematical spline defined by the stored binary64 parameters. Floating-point evaluation and IV inversion are tested separately.

- The `Surface` constructor reruns the exact certificate. Proofs are cached per slice and per pair of adjacent slices, keyed on the exact stored numbers, so a slice already proven (for example a fitted expiry inside a surface with inserted slices) is not proven again. That certificate checks four things in integer Bernstein arithmetic:
    - variance stays positive;
    - the density stays nonnegative on every polynomial segment;
    - both infinite affine wings are valid;
    - total variance does not decrease between adjacent expiries, at common $k$ over the merged knot partitions and the tails.
- A failed obligation raises a subclass of `Rejected`:
    - `Violation` when the exact spline provably breaks the condition. The exception's `k` attribute is a witness strike for a failed cell (the polynomial is negative there) and $\pm\infty$ for reversed tail slopes; for a failed wing (Lee bound, outward slope or wing quadratic) it is the end knot where the wing starts, which need not itself be a witness.
    - `Inconclusive` when the sufficient test runs out of subdivisions (depth nine) without finding a witness, for example at a tangency.

  The certificate is sound but not complete: a rejection is not a proof of arbitrage. Invalid input raises plain `Rejected`. In every case, treat the exception as a failed update and never publish a fallback surface. [docs/certificate.md](docs/certificate.md) maps each obligation to the arbitrage conditions it enforces.
- A certified fit can still fit the quotes poorly, especially where few strikes are quoted. The method is a bounded local search, with no guarantee of a global optimum.

The criterion follows Gatheral and Jacquier, [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646).

## Code map

- `src/smileforge/family.py`: spline families: the interface, `Natural` (the LSCW basis and its evaluation) and `family_of`.
- `src/smileforge/bspline.py`: `Clamped`, the clamped cubic B-spline family, with exact coefficients by the Cox–de Boor recursion.
- `src/smileforge/surface.py`: smile evaluation, normalized calls and interpolation in time.
- `src/smileforge/fit.py`: `fit_lscw`, a robust Gauss–Newton fit with priors and banded term smoothing (on by default); `project`; and `fit`, which calls a model by name.
- `src/smileforge/cvi.py`: `fit_cvi`, the quadratic program of convex volatility interpolation in Clarabel's form.
- `src/smileforge/build.py`: `build_surface`, the operations in sequence for any family, and the `Result` of a fit.
- `src/smileforge/repair.py`: numerical proposals. It linearizes the active constraints and solves for corrections with a dual NNLS step.
- `src/smileforge/exact.py`: the independent all-strike certificate, in Python integers and fractions, with proofs cached per slice and per adjacent pair.
- `src/smileforge/insert.py`: certified slices inserted between the expiries, with a repair of the gaps that fail.

Everything else supports the research and is never imported by `smileforge`:

- `src/experiments/`: data collection and benchmarks ([src/experiments/README.md](src/experiments/README.md)).
    - `collect/`: snapshot collectors (SPX from Yahoo and ThetaData, Deribit public API, frozen quote caches).
    - `benchmark/`: LSCW and CVI, each as fitted and followed by the three operations (repair, insert, certify), run in the same locked environment (the `bench` group).
    - `demo.py`: controlled synthetic markets; `replay.py`: the regression benchmark.
- `docs/`: [certificate.md](docs/certificate.md) (the obligations and the arbitrage conditions they enforce) and [note/certified-surfaces.tex](docs/note/certified-surfaces.tex) (a short LaTeX note with the mathematics of the method and the benchmark findings; `make note` builds the PDF, and `python -m experiments.note_figure` and `python -m experiments.note_basis` regenerate its figures, `docs/figures/note-smiles.pdf` and `docs/figures/note-basis.pdf`).
- `data/`: `fixtures/` (regression fixtures, tracked) and `manifest.csv` (every frozen snapshot with its SHA-256, tracked). `snapshots/` and `results/` hold the snapshots and raw benchmark outputs; they stay out of git.

## Development

- `make check` runs ruff (lint and format check), codespell and ty; `make format` applies ruff's fixes and formatting.
- `make test` runs pytest with coverage, `make test-lowest` runs it against the lowest supported NumPy, SciPy and Clarabel.
- The pre-commit hooks (`make sync` installs them) run the same checks on every commit, and CI runs them on every pull request.
- [AGENTS.md](AGENTS.md) holds the conventions and the invariants a change must keep.

## Regression fixtures

`data/fixtures/replay_bars.csv` is a total-variance snapshot of SPY with error bars, measured from a published figure. Each row is `term rank, k, w, error`. Ranks stand in for maturities, so the IVs it implies are not observed market IVs. `replay_parameters_{a,b,c,d}.csv` hold fitted parameter rows for four published smile families. Only `b` passes the certificate. The other three fail it on purpose:

- `a` fails on tail-slope order;
- `c` and `d` fail on the butterfly condition.

The replay withholds successive pairs of strikes within each term, over five folds, and fits all terms jointly.
