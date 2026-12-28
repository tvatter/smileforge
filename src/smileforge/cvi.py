"""Convex volatility interpolation (CVI): Deschâtres, "Convex volatility
interpolation", Risk, February 2026. The fit is written from the paper.

With an anchor sigma*, an ATM volatility estimated before the fit, CVI's
implied variance at one expiry is sigma^2 = sigma*^2 f(z), z = k / a,
a = sigma* sqrt(T), with f a clamped cubic B-spline that continues along
its tangents. Its total variance a^2 f(k / a) is a slice of the family
Clamped whose level a is data. In units of f, where a quote is
IV^2 / sigma*^2, the program has no dimension. Over the B-spline weights of
all the expiries at once, it minimizes the sum over the expiries of

- (1/N) sum ((f(z_i) - mid_i) / (ask_i - bid_i))^2, over the N quotes with
  both sides;
- (q/N') sum p_i max(f(z_i) - ask_i, 0)^2, over the N' quotes with an ask
  only, with p_i their Black vegas at the ask over the sum of those, and
  q = sum 1 / (ask_i - bid_i)^2 over the quotes with both sides; and the
  same below the bid of the quotes with a bid only;
- smoothing * sum |f''(z_j+1) - f''(z_j)|, over the knots,

subject to the constraints of the paper's Table 1, in its order, with m the
outward slope of f at an end knot, and "at strikes" meaning at a number of
points evenly spaced on the knot range:

- f'' = 0 at the end knots;
- f >= 0 at the first expiry, at strikes;
- m >= 0;
- a^2 f(k / a) nondecreasing in T, at strikes of the shorter expiry;
- a m nondecreasing in T;
- a m <= 2, Lee's bound, less a small margin as it is strict;
- a nonnegative density, at strikes strictly between the end knots;
- a nonnegative density at the end knots, on the wing's side.

The last two are not convex: the first pass leaves them out, and each later
pass linearizes them at the solution of the one before.

The paper can also penalize the quotes with both sides, above their ask and
below their bid. This is the faster variant of its numerical results, which
penalizes the quotes with one side only: N' and the sum of the vegas are over
those. The optimum is not unique where an expiry has no quotes: only the
total variation and the constraints hold f there, and several shapes can
reach the same objective. The fit is the one that the solver stops at.

The option term_sd ties each expiry to the next, so that one without quotes
in a wing takes its shape there from the others. With s_i,j the slope of f
from knot j to knot j + 1 at expiry i, and N the mean number per expiry of
the quotes with both sides, it adds to the objective

  1/(2 N) sum (s_i+1,j - s_i,j)^2 / (2 term_sd^2 (T_i+1 - T_i)).

This term is not in the paper, whose author names a coupling across expiries
among what a production system adds. It is that of fit_lscw, and term_sd
means the same in both: the standard deviation, per square root of a year, of
the change in the slope of f between two knots. Hence 1/(2 N): fit_lscw sums
half the squares of errors in units of half the spread, where CVI averages,
over the quotes of an expiry, the squares of errors in units of the spread.
"""

import time
from importlib import import_module
from itertools import pairwise
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solveh_banded

from ._repair import center_metric
from .bspline import Clamped
from .build import _central, _lap, _result, _term_weights, build_surface
from .exact import Rejected

LEE = 2 * 0.999
# The default knots are multiples of 1 / GRID: the certificate's integers
# grow with the denominators of the knots.
GRID = 64
# The smallest spread of an expiry, relative to its median one. The Hessian
# squares their ratio: from about 1e-6 on, the solver returns a wrong optimum.
TIGHT = 1e-4
# The least f at which the density conditions are linearized. They need a
# positive one, which no constraint gives between the strikes of the others.
LOW = 0.05
# The weight of center_metric in the repair's metric, relative to the Hessian
# of the objective, by their traces (_Program.metric).
CENTER = 1e-5


def _count(value, name):
  """value as an int, once checked to be a positive whole number."""
  if (
    isinstance(value, (bool, np.bool_))
    or not np.isfinite(value)
    or value < 1
    or int(value) != value
  ):
    raise ValueError(f"{name} must be a positive integer")
  return int(value)


def _sparse(M, first, width):
  """Dense blocks M (n, r, d) as n * r sparse rows, block i on the d columns
  from first[i] on."""
  i, j, l = np.nonzero(M)
  n, r, _ = M.shape
  return sp.csr_array(
    (M[i, j, l], (i * r + j, first[i] + l)), shape=(n * r, width)
  )


def _one_sided(a, z, bid, ask, e, q):
  """The quotes with an ask only or a bid only: their mask, the signed root
  of the weight of their squared excess (positive for an ask) and their
  bound. a, z and e are per quote, q per expiry."""
  one = np.isfinite(ask) != np.isfinite(bid)
  a, z, e = a[one], z[one], e[one]
  above = np.isfinite(ask[one])
  bound = np.where(above, ask[one], bid[one])
  # Black's vega at the bound, up to factors common to the expiry. It is
  # relative to the largest one, so that far strikes do not underflow.
  v = a * np.sqrt(bound)
  log_vega = -0.5 * (v / 2 - a * z / v) ** 2
  side = 2 * e + above
  top = np.full(2 * len(q), -np.inf)
  np.maximum.at(top, side, log_vega)
  vega = np.exp(log_vega - top[side])
  share = vega / np.bincount(side, vega)[side]
  weight = q[e] * share / np.bincount(side)[side]
  return one, np.where(above, 1, -1) * np.sqrt(weight), bound


def _tied_solve(H, tie, y):
  """x with M x = y, both (n, p), for the block tridiagonal M with the blocks
  H on its diagonal and -tie[i] between i and i + 1."""
  if not tie.any():
    return np.linalg.solve(H, y[..., None])[..., 0]
  n, p = y.shape
  below = np.zeros((n, 3 * p, p))  # the columns of M from its diagonal down
  below[:, :p], below[:-1, p : 2 * p] = H, -tie
  i, j = np.indices((2 * p, p))
  band = below[:, i + j, j].swapaxes(0, 1).reshape(2 * p, n * p)
  return solveh_banded(band, y.ravel(), lower=True).reshape(n, p)


class _Program:
  """The quadratic program in Clarabel's form: minimize x'Px / 2 + q'x with
  A y = b on the first 2n rows and A y <= b on the others, y = x0 + scale x.

  y stacks the B-spline weights of the n expiries; bounds on the
  |differences| of their f'' at the knots; and the excess of each one-sided
  quote. The solver needs both parts of the change of variables:
  - x0, near the least-squares weights, makes the objective as small as the
    misfit. In the weights themselves it is the small difference of terms
    about 1e4 times larger, and the solver, whose tolerance is relative to
    those, stops about 1e-5 (relative) off the optimum instead of 1e-9;
  - scale gives the weights a unit second derivative. Without it, and rows
    of A of unit norm, the solver stalls just above its tolerance on 1
    market in 50."""

  def __init__(self, family, a, e, z, quotes, strikes, smoothing, term):
    """a: the levels; e, z: the expiry (sorted) and normalized strike of
    each quote; quotes: its mid, bid and ask in units of f; term: the
    _term_weights of the slopes of f from knot to knot."""
    self.family, self.a, self.strikes = family, a, strikes
    self.solve_ms = 0.0  # the solver's own time, over the calls of solve
    f, d, dd = family.at(np.array(family.knots), second=True)
    self.ends = f[[0, -1]], d[[0, -1]] * [[-1], [1]]  # f and m there
    self.curved = dd[[0, -1]]  # f'' there
    self.jumps = np.diff(dd, axis=0)  # of f'', from knot to knot
    X, target, cuts = self._misfit(e, z, quotes)
    tie = self._tie(term, cuts[-1] / len(a))
    self._objective(X, target, cuts, tie, smoothing)
    self._constraints()

  def _misfit(self, e, z, quotes):
    """The quotes with both sides as least squares: the rows X on the weights
    of their expiry, the targets, and the bounds of each expiry's rows. Those
    with one side go to excess: E w - excess <= bound, on the weights w of
    their expiry, both scaled so that the cost is excess^2."""
    B = self.family.at(z)[0]
    mid, bid, ask = quotes
    two = np.isfinite(ask - bid)
    count = np.bincount(e[two], minlength=len(self.a))
    if not count.all():
      raise ValueError(
        "Every expiry needs a quote with a bid and an ask on the knots"
      )
    cuts = np.r_[0, np.cumsum(count)]
    spread = (ask - bid)[two]
    median = np.array([np.median(spread[i:j]) for i, j in pairwise(cuts)])
    w = 1 / np.maximum(spread, TIGHT * median[e[two]])
    root = w / np.sqrt(count[e[two]])
    q = np.bincount(e[two], w**2)
    one, side, bound = _one_sided(self.a[e], z, bid, ask, e, q)
    self.excess = e[one], side[:, None] * B[one], side * bound
    return root[:, None] * B[two], root * mid[two], cuts

  def _tie(self, term, N):
    """The matrices of the term, which is half the sum over the gaps of
    c' tie c, with c the change of the weights from an expiry to the next.
    N: the mean number per expiry of the quotes with both sides. In the two
    cells next to 0, fit_lscw ties the mean and the difference of the slopes
    instead, its skew and curvature."""
    knots = np.array(self.family.knots)
    S = np.diff(self.family.at(knots)[0], axis=0) / np.diff(knots)[:, None]
    return (S.T * (term / (2 * N))[:, None]) @ S

  def _objective(self, X, target, cuts, tie, smoothing):
    """The change of variables, and P, q and the constant of the objective in
    the new ones; and its hessian in the weights, one block per expiry."""
    D, n, p = self.jumps, len(self.a), self.family.size
    gram = 2 * np.array([X[i:j].T @ X[i:j] for i, j in pairwise(cuts)])
    gram[:-1] += tie
    gram[1:] += tie
    # The total variation has no Hessian: its square stands in for it, so
    # that directions that the quotes leave free have a cost. For the change
    # of variables a relative ridge makes it definite.
    self.hessian = H = gram + 2 * smoothing * D.T @ D
    H = H + 1e-12 * np.trace(H, 0, 1, 2)[:, None, None] * np.eye(p)
    moment = 2 * np.add.reduceat(X * target[:, None], cuts[:-1])
    center = _tied_solve(H, tie, moment)
    at = np.repeat(center, np.diff(cuts), axis=0)
    error = np.einsum("ij,ij->i", X, at) - target
    gradient = 2 * np.add.reduceat(X * error[:, None], cuts[:-1])
    change = np.diff(center, axis=0)
    pull = np.einsum("ijk,ik->ij", tie, change)
    gradient[:-1] -= pull
    gradient[1:] += pull
    self.constant = error @ error + np.sum(change * pull) / 2
    unit = 1 / np.sqrt(np.diagonal(H, 0, 1, 2))

    t, k = len(D), len(self.excess[2])
    self.x0 = np.r_[center.ravel(), np.zeros(n * t + k)]
    self.scale = np.r_[unit.ravel(), np.ones(n * t + k)]
    self.q = np.r_[
      (unit * gradient).ravel(), np.full(n * t, smoothing), np.zeros(k)
    ]
    # The block of each expiry, then the one that ties it to the next.
    blocks = np.zeros((n, p, 2 * p))
    blocks[..., :p] = np.triu(gram * (unit[:, :, None] * unit[:, None, :]))
    blocks[:-1, :, p:] = -tie * (unit[:-1, :, None] * unit[1:, None, :])
    self.P = sp.block_diag(
      [
        _sparse(blocks, p * np.arange(n), n * p),
        sp.csr_array((n * t, n * t)),
        2 * sp.eye_array(k),
      ],
      format="csc",
    )

  def _constraints(self):
    """A and b, without the rows of the density, which solve adds."""
    a, D, slope, knots = self.a, self.jumps, self.ends[1], self.family.knots
    e, E, bound = self.excess
    n, p, t, k = len(a), self.family.size, len(D), len(bound)

    def each(M):  # the same block at every expiry
      return np.broadcast_to(M, (n, *M.shape))

    points = np.linspace(knots[0], knots[-1], self.strikes)
    B = self.family.at(points)[0]
    r = (a[:-1] / a[1:])[:, None]
    later = self.family.at(r * points)[0]  # at the same k
    r = r[..., None]
    bounds = np.tile(np.eye(t), (2, 1))
    A = [
      self._rows(each(self.curved)),
      self._rows(each(np.r_[D, -D]))
      - _sparse(each(bounds), n * p + t * np.arange(n), len(self.q)),
      self._rows(E[:, None], e)
      - _sparse(np.ones((k, 1, 1)), n * (p + t) + np.arange(k), len(self.q)),
      self._rows(-B[None]),
      self._rows(each(-slope)),
      self._rows(np.concatenate([r * r * B, -later], 2)),
      self._rows(np.concatenate([r * slope, -each(slope)[1:]], 2)),
      self._rows(a[:, None, None] * slope),
    ]
    b = [np.zeros(M.shape[0]) for M in A]
    b[2], b[-1] = bound, b[-1] + LEE
    self.A, self.b = sp.vstack(A, format="csr"), np.concatenate(b)

  def _rows(self, M, e=None):
    """Rows of blocks M on the weights of the expiries e (default: block i
    on those of expiry i, and the next ones if it is wider)."""
    e = np.arange(len(M)) if e is None else e
    return _sparse(M, self.family.size * e, len(self.q))

  def density(self, weights):
    """The density conditions linearized at weights, with f at least LOW:
    rows M w <= h."""
    a, knots = self.a[:, None], self.family.knots
    # Between the end knots: f'' >= h(f, f'), the paper's (2), where
    # h = -2 g^2 + f'^2 / (2 f) + a^2 f'^2 / 8 and g = 1 - z f' / (2 f).
    z = np.linspace(knots[0], knots[-1], self.strikes + 2)[1:-1]
    B, B1, B2 = self.family.at(z, second=True)
    f, d = np.maximum(weights @ B.T, LOW), weights @ B1.T
    g = 1 - z * d / (2 * f)
    by_f = -2 * g * z * d / f**2 - d**2 / (2 * f**2)
    by_d = 2 * g * z / f + d / f + a**2 * d / 4
    inside = by_f[..., None] * B + by_d[..., None] * B1 - B2
    # h less its linear part is -2 g^2 - a^2 f'^2 / 8.
    h = 2 * g**2 + a**2 * d**2 / 8
    # At an end knot, where f'' = 0: m <= h(f), the paper's (3) and (4),
    # where h = 2 f / (|z| + s) and s^2 = f + a^2 f^2 / 4.
    B, M = self.ends
    z, f = np.abs([knots[0], knots[-1]]), np.maximum(weights @ B.T, LOW)
    s = np.sqrt(f + a**2 * f**2 / 4)
    top = 2 * f / (z + s)
    by_f = 2 / (z + s) - top / (z + s) * (1 + a**2 * f / 2) / (2 * s)
    ends = M - by_f[..., None] * B
    rows = np.concatenate([inside, ends], 1)
    return self._rows(rows), np.c_[h, top - by_f * f].ravel()

  def solve(self, weights=None):
    """Clarabel's solution and the B-spline weights in it, with the density
    conditions linearized at weights, or left out."""
    clarabel = _clarabel()
    A, b = self.A, self.b
    if weights is not None:
      M, h = self.density(weights)
      A, b = sp.vstack([A, M]), np.r_[b, h]
    b, A = b - A @ self.x0, A @ sp.diags_array(self.scale)
    norm = np.sqrt((A * A).sum(axis=1))
    A, b = sp.csc_array(sp.diags_array(1 / norm) @ A), b / norm
    n, p = len(self.a), self.family.size
    cones = [
      clarabel.ZeroConeT(2 * n),
      clarabel.NonnegativeConeT(len(b) - 2 * n),
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    # With its regularization of the linear systems, 1e-8, it still stalls
    # above its tolerance on 1 program in 1,000. The second try, to the same
    # tolerance, starts over with 1e-7, 7% slower, which solved all of those.
    for regularization in 1e-8, 1e-7:
      settings.static_regularization_constant = regularization
      out = clarabel.DefaultSolver(
        self.P, self.q, A, b, cones, settings
      ).solve()
      self.solve_ms += 1e3 * out.solve_time
      y = self.x0 + self.scale * np.array(out.x)
      status = str(out.status) if np.isfinite(y).all() else "not finite"
      if status == "Solved":
        return out, y[: n * p].reshape(n, p)
    raise Rejected(f"Clarabel did not solve the program: {status}", "solver")

  def metric(self, weights):
    """The metric of the repair, per expiry: the Hessian of the objective at
    weights and a little of center_metric, for the directions that the quotes
    do not inform; and a unit entry for the level, which the repair holds."""
    H = self.hessian.copy()
    e, E, bound = self.excess
    on = np.einsum("ij,ij->i", E, weights[e]) > bound
    np.add.at(H, e[on], 2 * E[on, :, None] * E[on, None, :])
    C = center_metric(self.family)[1:, 1:]
    H += CENTER * np.trace(H, 0, 1, 2)[:, None, None] / np.trace(C) * C
    out = np.zeros((len(H), *np.add(H.shape[1:], 1)))
    out[:, 0, 0], out[:, 1:, 1:] = 1, H
    return out


def _clarabel() -> Any:
  # A compiled extension whose package hides its members from ty.
  try:
    return import_module("clarabel")
  except ImportError as exc:
    raise ImportError(
      "fit_cvi needs the solver Clarabel: pip install 'smileforge[cvi]'"
    ) from exc


def _knots(z, n):
  """n knots that span the normalized strikes z and at least [-1, 1], evenly
  spaced in asinh(z), so denser near the money, on each side of 0, which is
  one of them; rounded to multiples of 1 / GRID, the end knots outward."""
  lo, hi = min(z.min(), -1), max(z.max(), 1)
  u, v = np.arcsinh(lo), np.arcsinh(hi)
  left = int(np.clip(round((n - 1) * -u / (v - u)), 1, n - 2))
  u = np.r_[np.linspace(u, 0, left + 1), np.linspace(0, v, n - left)[1:]]
  knots = np.round(GRID * np.sinh(u))
  knots[[0, -1]] = np.floor(GRID * lo), np.ceil(GRID * hi)
  return np.unique(knots) / GRID


def _quotes(quotes):
  """The columns T, k, mid, bid and ask of the quotes, sorted by (T, k),
  NaN for a missing side or mid."""
  rows = np.array(quotes, float)
  if rows.ndim != 2 or rows.shape[1] not in (4, 5) or not len(rows):
    raise ValueError("Expected [T, k, IV, error] or [T, k, mid, bid, ask] rows")
  if rows.shape[1] == 4:
    if not np.isfinite(rows).all() or (rows[:, [0, 2, 3]] <= 0).any():
      raise ValueError(
        "Expected finite [T, k, IV, error] rows with T, IV and error positive"
      )
    t, k, iv, err = rows.T
    bid = np.where(iv > err, iv - err, np.nan)
    rows = np.column_stack([t, k, iv, bid, iv + err])
  rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))].T
  t, k, mid, bid, ask = rows
  if (
    not (np.isfinite([t, k]).all() and (t > 0).all())
    or np.isinf(rows).any()
    or (rows[2:] <= 0).any()
    or (np.isnan(bid) & np.isnan(ask)).any()
    or (bid >= mid).any()
    or (mid >= ask).any()
    or np.isnan(mid[np.isfinite(ask - bid)]).any()
  ):
    raise ValueError(
      "Expected [T, k, mid, bid, ask] rows with T positive, IVs positive or "
      "NaN, bid < mid < ask, a bid or an ask, and a mid where there are both"
    )
  return rows


def fit_cvi(
  quotes,
  knots=15,
  anchor=None,
  strikes=20,
  passes=2,
  smoothing=0.05,
  term_sd=np.inf,
  trace=None,
):
  """Fit quotes by convex volatility interpolation (module docstring), then
  certify and repair (build_surface).

  quotes are rows [T, k, mid IV, bid IV, ask IV], with T in years and
  k = log(K/F): the input of the paper. A side that is not quoted is NaN,
  and so may be the mid of a quote with one side; every expiry needs a quote
  with both. Rows [T, k, IV, IV error], those of fit_lscw, are read as a mid
  with bid and ask at IV - error and IV + error, or as an ask only if the
  error is not below the IV. What that form loses is a bid and an ask that
  are not symmetric around the mid, on which the weights depend, and the
  other quotes with one side only.

  strikes is the number of strikes of each constraint that holds at strikes
  only, passes the number of programs solved, the first without the density
  constraints, and smoothing the weight of the total variation of f''; the
  defaults are the paper's.

  term_sd ties the shapes of consecutive expiries, as in fit_lscw: it is the
  standard deviation, per square root of a year, of the change in the slope
  of f between two knots. It broadcasts to (expiries - 1, knots - 1), and an
  entry of +inf lets the slope jump there. The default, +inf, is the paper's
  program, which has no such term (module docstring).

  The paper leaves these choices open:

  - anchor is sigma*, the ATM volatility estimated before the fit, one or one
    per expiry in increasing order. By default it is that of fit_lscw's start:
    the total variance of the mids interpolated at k = 0, or, at an expiry
    quoted on one side of the forward only, its rate interpolated in time
    from the expiries quoted on both sides. With a few quotes per expiry,
    the volatility at the money of a first fit serves better, above all with
    a term_sd.
  - knots is the number of knots, the same for every expiry, or the knots
    themselves in z = k / (sigma* sqrt(T)). The paper asks for 0 among them,
    for a range that spans the strikes to fit, and for more of them near the
    money, up to the mid-to-high teens for liquid assets. A number places
    them evenly in asinh(z) on each side of 0, out to the outermost quotes
    and at least to -1 and 1, then rounds them to multiples of 1/64, the end
    knots outward, so that the certificate's integers stay small. Beyond
    knots given, a quote only counts above its ask.
  - The strikes of the constraints are evenly spaced in z: on the knot range,
    end knots included, for the variance and the calendar order, and strictly
    between the end knots for the density.
  - The margin on Lee's bound is 0.1%.
  - A spread counts as at least 1e-4 of the median one of its expiry, in
    variance, the unit of the weights. Those of the paper have no bound, and
    one spread near zero would leave the solver no digits for the other
    quotes.
  - Where the solution of a pass has f below 0.05, the density constraints of
    the next one are linearized at 0.05.

  The repair holds the levels, which are data. It takes as metric the
  Hessian of the program's objective, one block per expiry, with the square
  of the total variation in place of it, plus 1e-5 of center_metric, relative
  to the Hessian by their traces. An expiry with few quotes leaves directions
  almost free in the Hessian alone, and the repair would swing its slice along
  them.

  The returned surface is always certified: Rejected is raised if the solver
  does not reach its tolerance in a pass, and if the slices do not certify
  even after their repair. In a Result, steps counts the passes. Needs
  Clarabel, the extra smileforge[cvi].

  trace, a dict, records what it does in fit_lscw, with the solver's own
  time over the passes (solve_ms, a part of fit_ms) and the objective of the
  last pass (objective). It changes no result.
  """
  t0 = time.perf_counter()
  strikes, passes = _count(strikes, "strikes"), _count(passes, "passes")
  if not (np.isfinite(smoothing) and smoothing >= 0):
    raise ValueError("Expected a finite, nonnegative smoothing")
  t, k, mid, bid, ask = _quotes(quotes)
  times, e = np.unique(t, return_inverse=True)
  n, seen = len(times), np.isfinite(mid)
  if len(np.unique(e[np.isfinite(ask - bid)])) < n:
    raise ValueError(
      "Every expiry needs a quote with a bid and an ask, that is an error "
      "below the IV in rows [T, k, IV, error]"
    )
  if anchor is None:
    w = _central(t[seen], k[seen], (t * mid**2)[seen])
    anchor = np.sqrt(w / times)
  anchor = np.asarray(anchor, float)
  if (
    anchor.shape not in ((), (n,))
    or not np.isfinite(anchor).all()
    or (anchor <= 0).any()
  ):
    raise ValueError(f"Expected a positive anchor, or one per expiry ({n})")
  anchor = np.broadcast_to(anchor, n)
  a = anchor * np.sqrt(times)
  z = k / a[e]
  if np.ndim(knots) == 0:
    knots = _knots(z, _count(knots, "knots"))
  family = Clamped(np.asarray(knots, float))
  # The paper leaves quotes outside the knots out of the least squares and
  # of the penalty below the bid.
  outside = (z < family.knots[0]) | (z > family.knots[-1])
  f = np.array([mid, np.where(outside, np.nan, bid), ask]) ** 2 / anchor[e] ** 2
  term = _term_weights(term_sd, times, len(family.knots) - 1)
  program = _Program(family, a, e, z, f, strikes, smoothing, term)
  out, weights = program.solve()
  for _ in range(passes - 1):
    out, weights = program.solve(weights)
  metric = program.metric(weights)
  _lap(trace, "fit_ms", t0)
  if trace is not None:
    trace.update(solve_ms=program.solve_ms)
    trace.update(objective=out.obj_val + program.constant)
  built = build_surface(times, np.c_[a, weights], family, metric, True, trace)
  error = np.nanmean([(ask - mid)[seen], (mid - bid)[seen]], axis=0)
  return _result(built, passes, e[seen], t[seen], k[seen], mid[seen], error)
