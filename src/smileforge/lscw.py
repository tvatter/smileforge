"""LSCW: a robust direct fit in normalized smile parameters, with exact final
checks."""

import time

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from .build import _build, _central, _lap, _result, _term_weights
from .natural import Natural, basis, validate_grid

RUNGS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def coverage_grid(quotes, h=0.5):
  """Knot grid that covers the quoted moneyness.

  Knots at 0 and +-h, then doubling (2h, 4h, ...) out to an outer knot on
  each side: the most extreme quoted z = k/a over all expiries, rounded up
  to the next of RUNGS. The outer knot is capped at the last rung, 32:
  quotes beyond z = +-32 lie on the affine wing past it. a is each
  expiry's ATM total standard deviation, estimated as fit_lscw's start does,
  so that an expiry quoted on one side of the forward takes its level from
  the others. Rows are [T, k, IV, ...], as for fit_lscw: finite, with T and IV
  positive. The default h suits tight, long-dated SPX quotes, whose curvature
  lies within |z| < 1.
  """
  rows = np.asarray(quotes, float)
  if (
    rows.ndim != 2
    or rows.shape[1] < 3
    or not len(rows)
    or not np.isfinite(rows).all()
    or (rows[:, [0, 2]] <= 0).any()
  ):
    raise ValueError(
      "Expected finite [T, k, IV, ...] rows with T and IV positive"
    )
  if not (np.isfinite(h) and 0 < h < RUNGS[0]):
    raise ValueError(f"Expected 0 < h < {RUNGS[0]}")
  t, k, iv = rows[np.lexsort((rows[:, 1], rows[:, 0]))][:, :3].T
  _, idx = np.unique(t, return_inverse=True)
  z = k / np.sqrt(_central(t, k, t * iv**2))[idx.reshape(-1)]

  def side(extreme):
    edge = next((r for r in RUNGS if r >= extreme), RUNGS[-1])
    out, v = [h], 2 * h
    while v < edge:
      out.append(v)
      v *= 2
    # out[-1] < edge: h < RUNGS[0], and every later v appended was < edge.
    out.append(edge)
    return out

  put, call = side(-z.min()), side(z.max())
  return validate_grid((*(-x for x in put[::-1]), 0.0, *call))


def roughness(grid):
  """Matrix R with beta @ R @ beta the sum of the squared changes of f'' from
  each knot to the next. CVI adds up their absolute values. f'' is zero at the
  end knots, so only straight lines cost nothing."""
  B = basis(grid)
  jump = np.diff(B.at(B.z, second=True)[2], axis=0)
  return jump.T @ jump


def _loss(grid, x, idx, k, w, err, split, prior, sd, huber, rough):
  a = np.exp(x[idx, 0])
  z = k / a
  H, D = basis(grid).at(z)
  f = 1 + np.einsum("ij,ij->i", H, x[idx, 1:])
  d = np.einsum("ij,ij->i", D, x[idx, 1:])
  u = (a * a * f - w) / err
  J = np.column_stack([2 * f - z * d, H]) * (a * a / err)[:, None]
  wt = huber / np.maximum(huber, abs(u))
  Y = wt[:, None] * J
  # One small product per expiry (quotes are sorted by expiry).
  ends = np.r_[split[1:], len(u)]
  hess = np.stack([Y[l:r].T @ J[l:r] for l, r in zip(split, ends)])
  hess += np.eye(x.shape[1])[None, :, :] / sd[:, :, None] ** 2
  grad = np.add.reduceat(Y * u[:, None], split, axis=0) + (x - prior) / sd**2
  hess += rough
  grad += x @ rough
  near = np.minimum(abs(u), huber)
  cost = np.sum(near * (2 * abs(u) - near)) + np.sum((x @ rough) * x)
  return hess, grad, (cost + np.sum(((x - prior) / sd) ** 2)) / 2


def _term_step(x, h, g, weight):
  # Add sum ||beta[j+1]-beta[j]||^2 * weight / 2.
  # The within-expiry block has bandwidth d-1. Only the d-th subdiagonal
  # is needed for the coupling. Its first entry per expiry (level) is 0.
  n, d = x.shape
  delta = np.diff(x, axis=0) * weight
  g[:-1] -= delta
  g[1:] += delta
  band = np.zeros((d + 1, n, d))
  for off in range(d):
    band[off, :, : d - off] = np.diagonal(h, offset=-off, axis1=1, axis2=2)
  band[0, :-1] += weight
  band[0, 1:] += weight
  band[d, :-1] = -weight
  L = cholesky_banded(band.reshape(d + 1, n * d), lower=True)
  return L, cho_solve_banded((L, True), g.ravel()).reshape(n, d)


def fit_lscw(
  quotes,
  grid=None,
  prior_sd=None,
  max_steps=30,
  huber=3.0,
  term_sd=0.5,
  roughness_sd=0.7,
  trace=None,
):
  """Fit rows [time in years, log(K/F), Black IV, one-sigma IV error].

  All vols are absolute decimals. grid is a knot grid or a Natural family, by
  default coverage_grid(quotes). The fit starts from, and its prior is
  centered on, the interpolated central total variance and a flat shape. An
  expiry quoted on one side of the forward only takes the central variance
  rate (w/T) interpolated in time from the expiries quoted on both sides.

  prior_sd broadcasts to (terms, knots) in [log(level), skew, curv, ...]
  coordinates; by default 0.15 on log(level) and 30 on the shape
  parameters. roughness_sd keeps each shape from wiggling: it is the
  standard deviation of the change of f'' from a knot to the next, and
  +inf turns it off. term_sd penalizes changes in shape between adjacent
  expiries as a random walk in time: the scale between T_i and T_(i+1) is
  term_sd * sqrt(T_(i+1) - T_i), so 0.5 per square-root year is about 0.14
  over a month. It broadcasts to (terms-1, knots-1); +inf turns it off,
  and an entry of +inf allows an event discontinuity in that gap.

  A residual beyond huber errors counts linearly instead of quadratically.
  The Gauss-Newton steps end with one that changes no parameter by 1e-4 or
  more. One that raises the objective is taken again, half as long, until it
  does not.
  max_steps bounds the number of steps, each halving included: a result with
  that many `steps` may not have converged.

  The returned surface is always certified. A poor fit to quotes is possible.

  trace, a dict, records for benchmarks the wall time (ms) of each stage:
  fit_ms (from the call to the fitted parameters), then what
  `build_surface` records. It changes no result.
  """
  t0 = time.perf_counter()
  rows = np.asarray(quotes, float)
  if (
    rows.ndim != 2
    or rows.shape[1] != 4
    or not len(rows)
    or not np.isfinite(rows).all()
    or (rows[:, [0, 2, 3]] <= 0).any()
  ):
    raise ValueError(
      "Expected finite [T, k, IV, error] rows with T, IV and error positive"
    )
  if (
    not np.isfinite(huber)
    or huber <= 0
    or int(max_steps) != max_steps
    or max_steps < 1
  ):
    raise ValueError("Expected positive Huber threshold and step budget")
  if grid is None:
    grid = coverage_grid(rows)
  family = grid if isinstance(grid, Natural) else Natural(grid)
  grid = family.knots
  t, k, iv, e = rows[np.lexsort((rows[:, 1], rows[:, 0]))].T
  times, split, idx = np.unique(t, return_index=True, return_inverse=True)
  idx = idx.reshape(-1)
  n, m = len(times), len(grid)
  w, err = t * iv**2, 2 * t * iv * e
  prior = np.zeros((n, m))
  prior[:, 0] = 0.5 * np.log(_central(t, k, w))
  x = prior
  sd = np.broadcast_to(
    [0.15] + [30.0] * (m - 1) if prior_sd is None else prior_sd, x.shape
  )
  if not np.isfinite(sd).all() or (sd <= 0).any():
    raise ValueError("Expected positive, finite prior scales")
  roughness_sd = np.asarray(roughness_sd, float)
  if roughness_sd.ndim or np.isnan(roughness_sd) or roughness_sd <= 0:
    raise ValueError("Expected a positive roughness scale")
  rough = np.zeros((m, m))
  if np.isfinite(roughness_sd):  # +inf: no roughness prior
    rough[1:, 1:] = roughness(grid) / roughness_sd**2
  term = _term_weights(term_sd, times, m - 1)
  term = np.column_stack([np.zeros(n - 1), term])  # none on the level
  with np.errstate(over="raise", invalid="raise", divide="raise"):
    least, best, step, share = np.inf, x, np.zeros_like(x), 1.0
    for iteration in range(1, int(max_steps) + 1):  # noqa: B007 (read after the loop)
      H, g, cost = _loss(
        grid, x, idx, k, w, err, split, prior, sd, huber, rough
      )
      cost += np.sum(term * np.diff(x, axis=0) ** 2) / 2
      if cost > least:  # too far: half as far, now alike for all expiries
        share /= 2
        x = best - share * step
        continue
      least, best = cost, x
      if n > 1:
        h, step = _term_step(x, H, g, term)
      else:
        h, step = H, np.linalg.solve(H, g[..., None])[..., 0]
      damp = np.maximum(
        1, np.maximum(abs(step[:, 0]) / 0.20, abs(step[:, 1:]).max(1) / 1.0)
      )
      # Tied expiries damped each on its own need not go downhill together.
      share = 1 / damp.max()
      x = x - step / damp[:, None]
      if abs(step).max() < 1e-4:
        break
    fitted = np.c_[np.exp(x[:, 0]), x[:, 1:]]
    _lap(trace, "fit_ms", t0)
  # A repair holds the local curvature from the last iteration fixed.
  # It couples the expiries (term smoothing), as a banded factor.
  built = _build(times, fitted, x, family, h, False, trace)
  return _result(built, iteration, idx, t, k, iv, e)
