# smileforge: certified arbitrage-free European volatility surfaces

The smileforge package fits implied-volatility surfaces for European options. Each expiry is a natural cubic spline in normalized moneyness with a few interpretable parameters. A numerical solver proposes the fit. An independent check in exact rational arithmetic then certifies that the surface has no static arbitrage at any strike, from time zero to the last expiry, before the fit is published.

## Model

Let $k=\log(K/F_T)$, $a_i=\sigma_{\mathrm{ATF},i}\sqrt{T_i}$ and $z=k/a_i$. Each expiry has total variance

$$w_i(k)=T_i\,\sigma_i(k)^2=a_i^2 f_i(z),\qquad f_i(z)=1+\sum_r\beta_{i,r}\,\varphi_r(z).$$

The basis functions $\varphi_r$ are fixed functions of a grid of normalized knots shared by all expiries, one per cell, and the shape parameters $\beta$ weight them. A row of parameters is `[level, skew, curv, put1, call1, ...]`:

- `level` is $a_i$.
- `skew` and `curv` are the central finite differences of $f$ at zero.
- `put*` and `call*` are the successive outward secant slopes of the wings.

So the shape parameters set the slope of $f$ on each cell. The basis functions are natural cubic splines, continued along their tangent lines outside the knots, which smooth the corners; on each cell, $f$ is a cubic whose coefficients are linear in $\beta$.

`parameter_names(grid)` gives the column order. By default `fit` builds the grid from the quotes with `coverage_grid(quotes)`: knots at 0 and ±0.5, then doubling (±1, ±2, ±4, ...) out to an outer knot on each side that covers the most extreme quoted $z$ of any expiry, rounded up to 2, 3, 4, 6, 8, 12, 16, 24 or 32. The knots at ±0.5 follow tight long-dated quotes (SPX) whose curvature lies within $|z|<1$; without them the fit bends the inner cells by moving unquoted outer knots. The fixed grids of the benchmark are in `GRIDS` (`G5`, `G7`, `G8`, `W10`). Any custom grid also works if it increases strictly, contains zero, has at least two knots on each side, and has its two knots nearest zero placed symmetrically.

## Install and run

The package needs Python 3.11 or later, with NumPy and SciPy only:

```sh
pip install git+https://github.com/tvatter/smileforge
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
from smileforge import fit, parameter_names, certify

truth, quotes, _ = synthetic("event")
r = fit(quotes)
s = r.surface  # certified, with 4 inserted slices per gap
print(parameter_names(s.grid), r.fitted.parameters[0])
print(r.steps, r.repairs, r.iv_rmse, r.within_error, r.max_error_units)
print(s.iv(0.25, [-0.15, 0.0, 0.15]))
print(s.call(0.25, 0.0))  # C / (D_T F_T)
assert certify(s.grid, s.parameters)
print(r.refinement.rejected)  # gaps left without inserted slices, usually none
```

### Input

Each input row is `[T, log(K/F), IV, IV error]`:

- T is a positive year fraction.
- F is the forward for that expiry.
- IV and its error are decimals. An error of 0.001 is 10 IV basis points.

Each observation enters the loss on its own.

### Fitting options

- `fit` minimizes a Huber loss on total-variance residuals $(w_i(k)-T\sigma^2)/(2T\sigma\,\delta\sigma)$. The parameters have Gaussian priors, with scales set by `prior_sd` in (log-level, shape) coordinates: 0.15 on the log-level and a weak 3 on the shape parameters by default.
- `roughness_sd` (default 3) adds a prior on the roughness of each smile, $\int f''(z)^2\,dz$ over the knots, divided by twice its square. It is the quantity the natural spline minimizes between its knots, and it lets unquoted outer cells continue the trend of the quoted ones instead of flattening.
- `grid` defaults to the grid of a `previous`, `start` or `prior_center` surface, so that a sequence of fits keeps one grid, and otherwise to `coverage_grid(quotes)`.
- A matched `previous` surface sets both the starting point and the prior center. To separate the two, pass `start` (numerical initialization only) or `prior_center` (prior only).
- `term_sd` (default 0.5) penalizes differences in shape between adjacent expiries as a random walk in time: the scale between two expiries is `term_sd` times the square root of their gap in years, about 0.15 over a month. Set an entry to `inf` at an event, and expiries on either side of it are no longer smoothed together. Calendar constraints still apply there.
- `slices` (default 4) sets how many slices `fit` inserts between adjacent expiries (see below); `slices=0` returns the fitted expiries only. `r.surface` is the published surface, `r.fitted` the fitted expiries alone and `r.refinement` the report of the insertion (`None` when `slices=0`). A refined surface can serve as `previous`, `start` or `prior_center`: its rows at the expiries are used.
- `project(times, parameters, grid)` corrects a set of supplied parameters locally until they are feasible, and returns `(surface, steps)`: a certified surface and the number of correction steps.

### Evaluating the surface

- `s.iv(T, k)`, `s.call(T, k)` and `s.otm(T, k)` accept any $0<T\le T_{\text{last}}$. `otm` returns the out-of-the-money normalized price (put for $k<0$). It is computed in log space, so it keeps full relative precision in the wings.
- Before the first expiry, total variance scales linearly in time at fixed $k$.
- Between two slices, the surface interpolates total variance linearly in time at fixed $k$ where the certificate proves the density of every such mixture nonnegative (`Surface.linear` flags those gaps); the IV accessor then needs no inversion. `Surface` tries this on every gap unless its `linear` argument says otherwise.
- In any other gap, the surface interpolates normalized calls at fixed $K/F_T$. The weight does not depend on the strike. This is the construction of Gatheral–Jacquier Lemma 5.1 (§5.3), whose weight is linear in the ATM total standard deviation and nearly ATM-consistent; ours makes ATM total variance exactly linear in time, and reduces to theirs at short maturity. The IV accessor inverts the prices numerically.
- When expiries are far apart, that blend is dominated in the wings by the later expiry's price, which inflates the wing implied volatilities between them, and total variance linear in time at fixed $k$ ignores that smiles widen like $\sqrt{T}$ in $k$. `fit` therefore calls `refine(s, slices=4)`, which inserts slices in each gap, with ATM total variance and shape linear in time and the outward wing slopes kept in order, and certifies the refined surface. A gap whose inserted slices fail the certificate is repaired, with the fitted slices held fixed, and certified again. Calls are blended between inserted slices. It returns `Refined(surface, expiries, rejected, checks, repairs)`; a gap that still fails keeps no inserted slice and is listed in `rejected`, with the failed check in `checks`; it interpolates total variance linearly where the certificate allows, and blends calls otherwise. With `slices=0`, `fit` tries linear total variance on every gap between fitted expiries.

## Scope of the guarantee

The certificate covers static arbitrage for European options under these assumptions:

- deterministic discounting;
- proportional carry;
- positive forwards.

It holds for every positive strike, from time zero to the last fitted expiry. It concerns the mathematical spline defined by the stored binary64 parameters. Floating-point evaluation and IV inversion are tested separately.

- The `Surface` constructor reruns the exact certificate. Proofs are cached per slice and per pair of adjacent slices, keyed on the exact stored numbers, so a slice already proven (for example a fitted expiry inside a refined surface) is not proven again. That certificate checks four things in integer Bernstein arithmetic, and a fifth on the gaps where linear total variance is tried:
    - variance stays positive;
    - the density stays nonnegative on every polynomial segment;
    - both infinite affine wings are valid;
    - total variance does not decrease between adjacent expiries, at common $k$ over the merged knot partitions and the tails;
    - (tried gaps) the density of $(1-u)w_i+uw_{i+1}$ stays nonnegative for every $k$ and every $u\in[0,1]$; a gap where this fails blends calls instead, which the first four already cover.
- A failed obligation raises a subclass of `Rejected`:
    - `Violation` when the exact spline provably breaks the condition. The exception's `k` attribute gives a witness strike.
    - `Inconclusive` when the sufficient test runs out of subdivisions (depth nine) without finding a witness.

  Invalid input raises plain `Rejected`. In every case, treat the exception as a failed update and never publish a fallback surface. [docs/certificate.md](docs/certificate.md) maps each obligation to the arbitrage conditions it enforces.
- A certified fit can still fit the quotes poorly, especially where few strikes are quoted. The method is a bounded local search, with no guarantee of a global optimum.

The criterion follows Gatheral and Jacquier, [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646).

## Code map

- `src/smileforge/surface.py`: spline basis, smile evaluation, normalized calls and interpolation in time.
- `src/smileforge/fit.py`: robust Gauss–Newton fit, priors, optional banded term smoothing, and projection.
- `src/smileforge/repair.py`: numerical proposals. It linearizes the active constraints and solves for corrections with a dual NNLS step.
- `src/smileforge/exact.py`: the independent all-strike certificate, in Python integers and fractions, with proofs cached per slice and per adjacent pair.
- `src/smileforge/refine.py`: certified refinement in time.

Everything else supports the research and is never imported by `smileforge`:

- `src/experiments/`: data collection and benchmarks ([src/experiments/README.md](src/experiments/README.md)).
    - `collect/`: snapshot collectors (SPX from Yahoo and ThetaData, Deribit public API, frozen quote caches).
    - `benchmark/`: the comparison against CVI and fast-vollib, run in the same locked environment (the `bench` group).
    - `demo.py`: controlled synthetic markets; `replay.py` and `legacy_projection.py`: the regression benchmark and an earlier SLSQP projection kept for comparison.
- `docs/`: [certificate.md](docs/certificate.md) (the obligations and the arbitrage conditions they enforce), [benchmark.md](docs/benchmark.md) (findings and the recommended configuration) and [note/certified-surfaces.tex](docs/note/certified-surfaces.tex) (a short LaTeX note with the mathematics of the method; `make note` builds the PDF, and `python -m experiments.note_figure` and `python -m experiments.note_basis` regenerate its figures, `docs/figures/note-smiles.pdf` and `docs/figures/note-basis.pdf`).
- `data/`: `fixtures/` (regression fixtures, tracked) and `manifest.csv` (every frozen snapshot with its SHA-256, tracked). `snapshots/` and `results/` hold the snapshots and raw benchmark outputs; they stay out of git.

## Development

- `make check` runs ruff (lint and format check), codespell and ty; `make format` applies ruff's fixes and formatting.
- `make test` runs pytest with coverage, `make test-lowest` runs it against the lowest supported NumPy and SciPy.
- The pre-commit hooks (`make sync` installs them) run the same checks on every commit, and CI runs them on every pull request.
- [AGENTS.md](AGENTS.md) holds the conventions and the invariants a change must keep.

## Regression fixtures

`data/fixtures/replay_bars.csv` is a total-variance snapshot of SPY with error bars, measured from a published figure. Each row is `term rank, k, w, error`. Ranks stand in for maturities, so the IVs it implies are not observed market IVs. `replay_parameters_{a,b,c,d}.csv` hold fitted parameter rows for four published smile families. Only `b` passes the certificate. The other three fail it on purpose:

- `a` fails on tail-slope order;
- `c` and `d` fail on the butterfly condition.

The replay withholds successive pairs of strikes within each term, over five folds, and fits all terms jointly.
