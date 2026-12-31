# smileforge: arbitrage-free volatility surfaces from spline slices

smileforge turns fitted volatility smiles, one per expiry, into a surface free of static arbitrage, at every strike and every date up to the last expiry. It works with any fit whose slices are cubic splines of the variance with straight wings:

- **Repair** moves slices that have arbitrage, in small steps, until they have none.
- **Certify** proves it for the stored numbers, at every strike and not on a grid. Without a proof, you get an exception and no surface.
- **Interpolate** averages the slices between two expiries so that the guarantee holds at every date.

Two fits come with it, for those who start from quotes: LSCW (level, skew, curvature, wing), our own, and CVI (convex volatility interpolation). The note [*Fit, Repair, Certify, Interpolate*](docs/note/certified-surfaces.tex) has the mathematics and the evidence on market data.

## Install

```sh
pip install git+https://github.com/tvatter/smileforge
# with Clarabel, the solver of the CVI fit:
pip install "smileforge[cvi] @ git+https://github.com/tvatter/smileforge"
```

It needs Python 3.11 or later, NumPy and SciPy.

## Quick start

### From your own slices

A slice is the total variance of one expiry, $w(k)=T\sigma(k)^2$ with $k=\log(K/F)$, written as $a^2f(k/a)$. The level $a$ is a scale, such as the at-the-money volatility times $\sqrt T$, which makes $f$ about one at the money; $f$ is a cubic spline with the same knots at every expiry, here given by its B-spline weights:

```python
from smileforge import Clamped, build_surface

times = [0.25, 0.5]  # years
family = Clamped([-4, -2, 0, 2, 4])  # the knots, in units of k / a
rows = [  # one slice per expiry: a, then the weights of f
  [0.10, 3.2, 2.8, 1.8, 1.0, 0.7, 0.8, 0.9],
  [0.14, 1.9, 1.6, 1.3, 1.0, 0.8, 0.8, 0.9],
]
r = build_surface(times, rows, family)
print(r.repairs)  # 1: the smiles crossed, and one repair step moved them
print(r.surface.iv(0.4, [-0.2, 0.0, 0.2]))  # any date up to 0.5, any k
```

### From quotes

```python
from smileforge import fit

quotes = [  # T, log(K/F), implied volatility, its error
  [T, k, 0.2 - 0.1 * k / T**0.5 + 0.1 * k**2 / T, 0.002]
  for T in (0.25, 0.5, 1.0)
  for k in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2)
]
r = fit(quotes)  # LSCW; fit(quotes, "cvi") for CVI
print(dict(zip(r.surface.family.names(), r.surface.parameters[0])))
```

T is in years, F the forward of the expiry, and volatilities are decimals. The error, such as half the bid-ask spread, says how closely to follow a quote.

## The steps

`build_surface`, with which both fits end, certifies the slices as given and publishes them unchanged if they pass. If not, it repairs them together and certifies the result.

**The certificate** proves that every slice has a positive variance, a nonnegative density and valid wings, that none falls below the one before, and that the averages between them are free of arbitrage. These are the signs of finitely many polynomials. Floating point accepts a density that is clearly positive, under a proven bound on its errors; exact integer arithmetic decides everything else, and only it can reject. The note has the conditions and the proofs, and the docstring of [filter.py](src/smileforge/filter.py) the one of this bound.

**A rejection** is the exception `Rejected`, raised if the slices fail even after their repair. Keep the last surface then; never publish the slices. `check`, `slice` and `k` say what failed and where, and the class says why: `Violation` if there is arbitrage, `Inconclusive` if there is no proof either way, and `Rejected` itself if a step of the repair or the solver of CVI fails. A wrong argument, such as a missing number or expiries out of order, is a plain `ValueError`.

`certify(family, rows)` checks slices without moving them, and raises the same exceptions; `Rejected` itself then says that the rows or the family are invalid.

## Your own fit

Slices qualify if they are cubic splines of total or implied variance in $z=k/a$, on the same knots at every expiry and straight beyond the end knots. A spline of the volatility does not: its square is not a cubic. A *family* holds the knots and says what follows $a$ in a row:

- `Clamped(knots)`: the weights of $f$ in cubic B-splines, each end knot repeated four times: `c` in SciPy's `BSpline`. For a spline in another basis, take the weights that give its values at many points: `np.linalg.lstsq(family.at(z)[0], f(z))[0]`.
- `Natural(knots)`, or the bare knots: the parameters of [LSCW](#lscw), for natural splines with $f(0)=1$.
- Your own, with the interface in the docstring of `smileforge.Family`: for slices whose knots differ between expiries, for example, on the union of these knots.

Knots that are multiples of 1/64 make the exact tests much faster. Two options of `build_surface` describe the fit:

- `fixed_level=True`: $a$ is data, not a parameter, and the repair holds it.
- `metric`: what a move of each slice costs. Pass the Hessian of the fit in $\log a$ and the rest of the row: the repair then moves least where the quotes say most. It must be positive definite: add a small multiple of the identity where no quote informs a parameter. If the fit ties the expiries, leave the tie out. Without a metric, the repair keeps the center of each smile, and errors at the quotes can grow.

P-splines, for example, fit each expiry on its own, with a penalty on the second derivative of $f$ at the knots:

```python
import numpy as np
from scipy.linalg import block_diag
from smileforge import Clamped, build_surface, coverage_grid

quotes = np.array(quotes)  # those of the quick start
family = Clamped(coverage_grid(quotes))
penalty = family.at(np.array(family.knots), second=True)[2]
times, rows, metric = np.unique(quotes[:, 0]), [], []
for T in times:
  k, iv, error = quotes[quotes[:, 0] == T, 1:].T
  atm = np.interp(0, k, iv)
  a = atm * np.sqrt(T)
  f, sd = (iv / atm) ** 2, 2 * iv * error / atm**2  # at the quotes
  A = np.r_[family.at(k / a)[0] / sd[:, None], penalty]
  y = np.r_[f / sd, np.zeros(len(penalty))]
  rows.append([a, *np.linalg.lstsq(A, y, rcond=None)[0]])
  metric.append(block_diag(1, A.T @ A))  # 1 for the level, which is held

r = build_surface(times, rows, family, metric, fixed_level=True)
```

As fitted, these smiles fall to zero beyond the last call. The repair levels them off and hardly moves them at the quotes. Compare `r.surface.iv(T, k)` with your fit at one expiry: a row in the wrong units can still be free of arbitrage.

**Not every slice can be saved.** The repair takes 30 steps at most, which can last minutes on a surface of 50 expiries, and a wing that runs off too far stays rejected. A repaired slice also says little where there are no quotes. And if one expiry is far off, because of a wrong forward for example, the repair moves its neighbors to meet it: compare the errors at the quotes before and after. Keep the knots near them, as `coverage_grid` does, penalize what they do not determine, and leave expiries with few quotes to the interpolation. On 108 synthetic markets of the benchmark (seeds 0 to 8), the fit above is always saved, and all but twice with two more knots at ±8 and a hundredth of the penalty.

## The two fits

`fit(quotes, model="lscw", **options)` calls `fit_lscw` or `fit_cvi`, whose docstrings say more. Both return the `surface`, the number of `repairs` and the errors at the quotes.

### LSCW

The parameters `[level, skew, curv, put1, call1, ...]` are read off the smile: the at-the-money volatility times $\sqrt T$, the slope and the curvature of $f$ around the money, and its outward slopes from knot to knot in the wings. The fit, a robust least squares without constraints, is fast. `project` repairs parameters changed by hand.

- `grid=coverage_grid(quotes)`: the knots, at 0, ±0.5, ±1, then doubling, out to the last quotes, at least to ±2 and at most to ±32.
- `previous=None`: a surface for the same expiries, to start from and center the prior on.
- `prior_sd`: standard deviations of the prior, 0.15 on $\log a$ and 30 on the other parameters.
- `term_sd=0.5`: ties consecutive expiries, with this standard deviation of a parameter's change per square root of a year; `inf` across an event.
- `roughness_sd=0.7`: keeps a slice from wiggling where its quotes are few and wide: the standard deviation of the change of $f''$ from a knot to the next. A smaller one smooths more.
- `huber=3`: beyond this many quote errors, a residual counts linearly.
- `max_steps=30`: at most so many Gauss–Newton steps, halvings included. The fit usually ends after 3 to 7, later where quotes are far off the smile.

### CVI

`fit_cvi` is written from Deschâtres, "Convex volatility interpolation" (Risk, February 2026). One quadratic program fits all expiries, under constraints against arbitrage at finitely many strikes; the repair sees to the others. It reads an error as half a spread, or takes rows `[T, log(K/F), mid, bid, ask]` of volatilities, with NaN for a missing side.

- `knots=15`: their number, or the knots themselves.
- `anchor`: the at-the-money volatility in $a$, by default from the quotes. The repair holds it.
- `smoothing=0.05`: weight of the penalty on the total variation of $f''$.
- `term_sd=inf`: as in LSCW; not in the paper, and off.
- `strikes=20`: how many for each constraint.
- `passes=2`: programs solved in turn, the first without the density condition.

The defaults follow the paper. The evidence in our note also uses the knots of LSCW, less smoothing and tied expiries. This makes CVI much more accurate, about as much as LSCW:

```python
import numpy as np
from smileforge import coverage_grid, fit_cvi

T, k, mid_iv, _ = np.transpose(quotes)
grid = coverage_grid(np.c_[T, k, mid_iv])  # takes no NaN: no bid, no ask
r = fit_cvi(quotes, knots=grid, smoothing=0.005, term_sd=0.5)
```

## Evaluating the surface

A surface `s` has `s.iv(T, k)`, `s.call(T, k)` and `s.otm(T, k)`, for one date and any number of log-strikes. Prices are in units of the discounted forward. `otm` is the put for $k<0$ and the call otherwise, precise far in the wings.

Between two expiries, total variance $w=\sigma^2T$ is linear in time along rays from the origin: at the same $k/\sqrt w$, not at the same $k$. At the money, this is the usual rule. Away from it, the usual rule can give a negative density between two slices that have none, as `test_the_usual_rule_fails_where_rays_do_not` in [tests/test_surface.py](tests/test_surface.py) shows, and rays cannot. Before the first expiry, the smile keeps the shape $f$ and the at-the-money volatility of the first slice.

To store a surface, keep `s.times`, `s.parameters` and the knots, unrounded: `Surface(times, parameters, family)` certifies them again.

## Scope of the guarantee

- It covers static arbitrage in European options, under deterministic discounting, proportional carry and positive forwards.
- It is about the spline that the stored numbers define. Evaluating it adds rounding errors, which are tested, not proved.
- Between the expiries, it rests on a theorem of the [companion paper](docs/paper/averaging-smiles.tex) on averages of total variance along rays. With several expiries, each slice must meet its condition $-k\,w'(k)\le24$. This always holds at the money and wherever a smile rises away from it. Only a steep fall can break it, far beyond what quotes show: on slices fitted to market quotes, the largest value is below 1.
- The certificate can reject a surface without arbitrage: slices beyond this bound, for example, which the repair does not aim at.
- It promises no good fit: a certified surface can be far from the quotes, above all where they are few.

## Code map

In `src/smileforge/`:

- `build.py`: the steps in sequence.
- `_repair.py`, `exact.py`, `surface.py`: repair, certify, interpolate.
- `filter.py`: the signs of the certificate that floating point can prove.
- `family.py`: the interface of the families; `natural.py`, `bspline.py`: `Natural` and `Clamped`.
- `lscw.py`, `cvi.py`: the two fits.

The rest is not in the wheel: [src/experiments](src/experiments/README.md) collects option chains and takes P-splines, CVI, CVI-optimized and LSCW through the steps.

## Development

`make sync` installs the locked environment with [uv](https://docs.astral.sh/uv/) and the git hooks, `make check` runs the linters and the type checker, and `make test` the tests. [AGENTS.md](AGENTS.md) has the other commands, the conventions and the invariants.

## Regression fixtures

In `data/fixtures/`:

- `replay_bars.csv`: total variances of SPY with error bars, measured from a published figure, as `rank, k, w, error`. Ranks stand in for expiries.
- `replay_parameters_{a,b,c,d}.csv`: four published families of smiles. Only `b` passes the certificate: `a` fails on purpose on the order of the tail slopes, `c` and `d` on the butterfly condition.
- `replay_measured.json`: what `make replay` must print, times and versions excepted.
