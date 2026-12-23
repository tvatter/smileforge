"""Robust direct fit in normalized smile parameters, with exact final checks."""

import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from .exact import Rejected, validate_grid
from .family import Natural, basis, family_of
from .refine import Refined, _count, _lap, refine
from .repair import repair
from .surface import Surface


@dataclass(frozen=True)
class Result:
  surface: Surface  # published: refined between expiries unless slices=0
  steps: int
  repairs: int
  iv_rmse: float
  within_error: float
  max_error_units: float
  fitted: Surface  # the fitted expiries only (surface itself if slices=0)
  refinement: Refined | None  # None if slices=0


def _decode(x):
  out = x.copy()
  out[:, 0] = np.exp(x[:, 0])
  return out


def _proposal(grid, x, metric):
  try:
    y, it = repair(grid, x, metric)
  except (
    ValueError,
    RuntimeError,
    np.linalg.LinAlgError,
    FloatingPointError,
  ) as exc:
    raise Rejected("Could not solve the local projection") from exc
  return _decode(y), it


def _grid(grid):
  """The knots of a natural-spline family or of a bare grid (which means
  that family). fit and project only know LSCW's natural spline."""
  family = family_of(grid)
  if not isinstance(family, Natural):
    raise ValueError(
      "fit and project support natural-spline grids only, not "
      + type(family).__name__
    )
  return family.knots


def project(times, parameters, grid, scale=None):
  """Repair existing parameters, measured in log-level and shape scales.

  grid is a knot grid or a Natural family.
  Returns (verified Surface, number of correction steps). No optimality claim.
  """
  grid = _grid(grid)
  x = np.array(parameters, dtype=float, copy=True)
  if (
    x.ndim != 2
    or not len(x)
    or x.shape[1] != len(grid)
    or (x[:, 0] <= 0).any()
    or not np.isfinite(x).all()
  ):
    raise ValueError("Expected finite parameters with positive levels")
  x[:, 0] = np.log(x[:, 0])
  sd = np.broadcast_to(
    [0.01] + [0.1] * (len(grid) - 1) if scale is None else scale, x.shape
  )
  if np.any(sd <= 0) or not np.isfinite(sd).all():
    raise ValueError("Invalid projection scale")
  metric = np.eye(x.shape[1])[None, :, :] / sd[:, :, None] ** 2
  out, it = _proposal(grid, x, metric)
  return Surface(times, out, grid), it


def _central(t, k, w):
  """Central total variance, the ATM a^2, of each expiry.

  t, k and w are the quotes' times, log-moneyness and total variances,
  sorted by (t, k); the result follows np.unique(t). The variance at k = 0
  is interpolated from each expiry's quotes. An expiry quoted on one side
  of the forward only says little about its central variance: its rate
  w/T is interpolated in time from the expiries quoted on both sides, flat
  beyond them. With no such expiry, the nearest quote's variance is kept.
  Both fit's start and coverage_grid use it."""
  times, split = np.unique(t, return_index=True)
  ends = list(zip(split, np.r_[split[1:], len(t)]))
  central = np.array([np.interp(0.0, k[a:b], w[a:b]) for a, b in ends])
  both = np.array([k[a] <= 0 <= k[b - 1] for a, b in ends])
  if both.any():
    rate = np.interp(times, times[both], central[both] / times[both])
    central = np.where(both, central, times * rate)
  return central


RUNGS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def coverage_grid(quotes, h=0.5):
  """Knot grid that covers the quoted moneyness.

  Knots at 0 and +-h, then doubling (2h, 4h, ...) out to an outer knot on
  each side: the most extreme quoted z = k/a over all expiries, rounded up
  to the next of RUNGS. The outer knot is capped at the last rung, 32:
  quotes beyond z = +-32 lie on the affine wing past it. a is each
  expiry's ATM total standard deviation, estimated as fit's start does,
  so that an expiry quoted on one side of the forward takes its level from
  the others. Rows are [T, k, IV, ...], as for fit: finite, with T and IV
  positive.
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
  """Matrix R with beta @ R @ beta the integral of f''(z)^2 over the knots.

  f'' is linear on each cell and zero beyond the end knots, so the integral
  is exact: h (a^2 + a b + b^2) / 3 on a cell of width h with end values a
  and b. Linear shapes are in its null space."""
  B = basis(_grid(grid))
  z = B.z
  c = B.at(z, second=True)[2]  # f'' at the knots, zero at both ends
  a, b, h = c[:-1], c[1:], np.diff(z)
  return (
    np.einsum("j,ji,jk->ik", h, 2 * a + b, a)
    + np.einsum("j,ji,jk->ik", h, a + 2 * b, b)
  ) / 6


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
  hess += rough  # on the shape itself, whatever the prior center
  grad += x @ rough
  return hess, grad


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


def _matched(source, grid, times):
  """Parameters of a Surface or (terms, knots) array, as [log(level), shape].

  A Surface may hold more slices than the expiries, as a refined one does;
  its rows at the expiries are used."""
  if isinstance(source, Surface):
    times = tuple(map(float, times))
    rows = dict(zip(source.times, source.parameters))
    if source.family != Natural(grid) or not all(t in rows for t in times):
      raise ValueError("Warm start requires matching maturities and grid")
    source = [rows[t] for t in times]
  x = np.array(source, dtype=float)
  if (
    x.shape != (len(times), len(grid))
    or not np.isfinite(x).all()
    or (x[:, 0] <= 0).any()
  ):
    raise ValueError(
      "Expected one finite parameter row per maturity with positive level"
    )
  x[:, 0] = np.log(x[:, 0])
  return x


def fit(
  quotes,
  grid=None,
  previous=None,
  prior_sd=None,
  max_steps=6,
  huber=3.0,
  term_sd=0.35,
  start=None,
  prior_center=None,
  slices=4,
  roughness_sd=3.0,
  trace=None,
):
  """Fit rows [time in years, log(K/F), Black IV, one-sigma IV error].

  All vols are absolute decimals. grid, a knot grid or a Natural family
  (fit only fits LSCW's natural spline), defaults to the grid of a previous,
  start or prior_center Surface, so that a sequence of fits keeps one grid,
  and otherwise to coverage_grid(quotes). The optional previous surface,
  with identical expiries and grid, supplies the initial parameters and
  prior center. To separate the two effects pass start (numerical
  initialization only) or prior_center (prior only) instead; each is a
  matched Surface or a parameter array. The default for either is the
  data-based start: interpolated central total variance and a flat shape.
  An expiry quoted on one side of the forward only takes the central
  variance rate (w/T) interpolated in time from the expiries quoted on
  both sides.

  prior_sd broadcasts to (terms, knots) in [log(level), skew, curv, ...]
  coordinates; by default 0.15 on log(level) and 3 on the shape
  parameters. roughness_sd adds a prior on the roughness of each shape,
  the integral of f''(z)^2 over the knots divided by 2 roughness_sd^2;
  +inf turns it off. term_sd penalizes changes in shape between adjacent
  expiries as a random walk in time: the scale between T_i and T_(i+1) is
  term_sd * sqrt(T_(i+1) - T_i), so 0.35 per square-root year is about 0.1
  over a month. It broadcasts to (terms-1, knots-1); +inf turns it off,
  and an entry of +inf allows an event discontinuity in that gap.

  slices certified slices are inserted between adjacent expiries by
  `refine` (0 keeps the plain blend between fitted expiries); a warm start
  from a refined surface uses its rows at the expiries.
  The returned surface is always certified. A poor fit to quotes is possible.

  trace, a dict, records for benchmarks the wall time (ms) of each stage:
  fit_ms (from the call to the fitted parameters), repair_ms and
  certify_ms (the certificate of the fitted slices), then refine's; the
  expiries (times) and the parameter rows [a, beta] after the fit (fitted)
  and after the repair (repaired). It changes no result.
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
  slices = _count(slices)
  given = [s for s in (previous, start, prior_center) if isinstance(s, Surface)]
  if any(not isinstance(s.family, Natural) for s in given):
    raise ValueError(
      "A warm start needs a natural-spline surface: fit only fits Natural"
    )
  if grid is None:
    grid = given[0].family.knots if given else coverage_grid(rows)
  grid = _grid(grid)
  t, k, iv, e = rows[np.lexsort((rows[:, 1], rows[:, 0]))].T
  times, split, idx = np.unique(t, return_index=True, return_inverse=True)
  idx = idx.reshape(-1)
  n, m = len(times), len(grid)
  w, err = t * iv**2, 2 * t * iv * e
  if previous is not None and (start is not None or prior_center is not None):
    raise ValueError("Pass previous, or start and prior_center, not both")
  if previous is None:
    x = np.zeros((n, m))
    x[:, 0] = 0.5 * np.log(_central(t, k, w))
    prior = (
      x.copy() if prior_center is None else _matched(prior_center, grid, times)
    )
    if start is not None:
      x = _matched(start, grid, times)
  else:
    x = _matched(previous, grid, times)
    prior = x.copy()
  sd = np.broadcast_to(
    [0.15] + [3.0] * (m - 1) if prior_sd is None else prior_sd, x.shape
  )
  if not np.isfinite(sd).all() or (sd <= 0).any():
    raise ValueError("Expected positive, finite prior scales")
  roughness_sd = np.asarray(roughness_sd, float)
  if roughness_sd.ndim or np.isnan(roughness_sd) or roughness_sd <= 0:
    raise ValueError("Expected a positive roughness scale")
  rough = np.zeros((m, m))
  if np.isfinite(roughness_sd):  # +inf: no roughness prior
    rough[1:, 1:] = roughness(grid) / roughness_sd**2
  # Check term_sd before broadcasting: with one expiry it broadcasts to an
  # empty array, on which any test passes.
  ts = np.asarray(term_sd, float)
  if np.isnan(ts).any() or (ts <= 0).any():
    raise ValueError("Expected positive term scales")
  ts = np.broadcast_to(ts, (n - 1, m - 1))
  if n > 1:
    ts = ts * np.sqrt(np.diff(times))[:, None]
    wt = np.column_stack([np.zeros(n - 1), 1 / ts**2])
  else:
    wt = None
  with np.errstate(over="raise", invalid="raise", divide="raise"):
    for iteration in range(1, int(max_steps) + 1):  # noqa: B007 (read after the loop)
      h, g = _loss(grid, x, idx, k, w, err, split, prior, sd, huber, rough)
      if wt is not None:
        h, step = _term_step(x, h, g, wt)
      else:
        step = np.linalg.solve(h, g[..., None])[..., 0]
      damp = np.maximum(
        1, np.maximum(abs(step[:, 0]) / 0.20, abs(step[:, 1:]).max(1) / 1.0)
      )
      x -= step / damp[:, None]
      if abs(step).max() < 2e-7:
        break
    t0 = _lap(trace, "fit_ms", t0)
    # Hold the local curvature from the last iteration fixed during repair.
    out, repairs = _proposal(grid, x, h)
    t0 = _lap(trace, "repair_ms", t0)
    if trace is not None:
      trace.update(times=times, fitted=_decode(x), repaired=out)
      t0 = time.perf_counter()
    surface = Surface(times, out, grid)
    _lap(trace, "certify_ms", t0)
    a = out[idx, 0]
    H = basis(grid).at(k / a)[0]
    f = 1 + np.einsum("ij,ij->i", H, out[idx, 1:])
    residual = a * np.sqrt(f / t) - iv
  refined = refine(surface, slices, trace=trace) if slices else None
  return Result(
    refined.surface if refined else surface,
    iteration,
    repairs,
    float(np.mean(residual**2) ** 0.5),
    float(np.mean(abs(residual) <= e)),
    float(np.max(abs(residual) / e)),
    surface,
    refined,
  )
