"""Certified refinement of a surface in time.

Between two fitted expiries, `Surface` blends normalized calls with one weight
for all strikes. That is arbitrage-free, but in the wings the blended price
is dominated by the later expiry's, so between distant expiries the wing
implied volatilities are inflated. `refine` inserts slices inside each gap so
that the blend only spans short sub-gaps, and certifies the refined surface as
a whole. Inserted slices that fail are repaired with the fitted slices held
fixed.
"""

import time
from dataclasses import dataclass

import numpy as np

from .exact import Rejected
from .repair import repair
from .surface import Surface


@dataclass(frozen=True)
class Refined:
  surface: Surface  # certified, with the inserted slices
  expiries: tuple  # the fitted expiries, unchanged
  # Gaps i, between expiries[i] and expiries[i+1], left on the plain blend.
  rejected: tuple
  # The failed obligation of each rejected gap, aligned with `rejected`;
  # "spacing" when the expiries are too close (a few ulps) for slices
  # strictly between them.
  checks: tuple
  # Repair steps on the inserted slices of each gap, one entry per gap
  # (none with one expiry): 0 when they were not repaired (no slices, they
  # passed the certificate as interpolated, the gap is too short, or the
  # float constraints found nothing to change), -1 when the projection
  # could not be solved, and otherwise the steps taken, up to repair.STEPS
  # (10), which is also the count when the budget ran out.
  repairs: tuple


def _lap(trace, key, t0):
  """Add the wall time since t0 (ms) to trace[key] when there is a trace;
  return the time now."""
  now = time.perf_counter()
  if trace is not None:
    trace[key] = trace.get(key, 0.0) + 1e3 * (now - t0)
  return now


def _count(slices):
  """slices as an int, once checked to be a nonnegative whole number."""
  if (
    isinstance(slices, (bool, np.bool_))
    or not np.isfinite(slices)
    or slices < 0
    or int(slices) != slices
  ):
    raise ValueError("slices must be a nonnegative integer")
  return int(slices)


def refine(surface, slices=4, fixed_level=False, trace=None):
  """Insert `slices` certified slices between each pair of fitted expiries.

  In each gap, a^2 (the ATM total variance for Natural, where f(0) = 1; not
  for a family whose f(0) varies) and the shape coefficients are linear in
  time. Because a is concave in time, linear shapes alone can make an outward
  wing slope in k bulge past a tied neighbor and fail tail order. The shape
  is therefore corrected so that both outward slopes in k are linear in time:
  the least change of f on the knot range, weighted towards the center,
  subject to those two linear constraints (the shape parameters are
  basis-function weights, not knot values, so they cannot be edited one by one).

  The refined surface is certified as a whole. If it is rejected, each gap is
  checked on its own (its inserted slices and their adjacent pairs). The
  inserted slices of a gap that fails are repaired like fitted ones, with
  the fitted slices held fixed, in the same center-weighted norm of f, and
  certified again, also with their tails made linear in time again (both,
  or one side only, the other as repaired); a gap that still fails keeps
  the plain blend and is reported in `rejected`, with the check that
  failed last. So is a gap whose expiries are so close
  (a few ulps) that the inserted times do not lie strictly between them in
  strictly increasing order, with the check "spacing". Slices at the fitted
  expiries are unchanged.

  It works for any spline family of the surface (family.py). With
  `fixed_level`, the repair holds the levels of the inserted slices at
  their interpolated values and moves their shapes only, for a family
  whose level is data rather than a parameter.

  trace, a dict, records for benchmarks the wall time (ms) of each stage:
  insert_ms (building the inserted slices), certify_inserted_ms (the
  certificate of the surface with all of them, then of each gap on its
  own if it is rejected), gap_repair_ms and gap_certify_ms (the repair of
  the failing gaps and the certificates of their candidates and of the
  result, summed over gaps); the inserted slices as built (inserted: times
  and rows, before any repair), whether they certify as built
  (inserted_certified), and the counts of gaps, of gaps too short for
  slices (spacing), of gaps failing on their own (failing), rescued by
  the repair (rescued) and left on the plain blend (blend). It changes no
  result.
  """
  t0 = time.perf_counter()
  slices = _count(slices)
  if not isinstance(fixed_level, (bool, np.bool_)):
    raise TypeError("fixed_level must be a bool")
  fixed_level = bool(fixed_level)
  t, P = np.array(surface.times), np.array(surface.parameters)
  family = surface.family
  g = family.knots
  if slices == 0 or len(t) < 2:
    if trace is not None:
      trace.update(inserted=(t, P), inserted_certified=True)
      trace.update(gaps=0, spacing=0, failing=0, rescued=0, blend=0)
    return Refined(surface, surface.times, (), (), (0,) * (len(t) - 1))

  def at(z):
    return family.at(np.array([float(z)]))[0][0]

  # Outward wing slopes of f in z, linear in the shape coefficients. The
  # outward slopes of w(k) = a^2 f(k/a) in k are these multiplied by a; tail
  # order needs those nondecreasing in time.
  G = np.array([at(g[0] - 1) - at(g[0]), at(g[-1] + 1) - at(g[-1])])
  z = np.linspace(g[0], g[-1], 81)
  omega = np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3
  H = family.at(z)[0] * np.sqrt(omega)[:, None]
  Mi = np.linalg.inv(H.T @ H + 1e-10 * np.eye(H.shape[1]))
  K = Mi @ G.T @ np.linalg.inv(G @ Mi @ G.T)
  u = np.arange(1, slices + 1) / (slices + 1)
  # Repair metric per slice, in (log a, beta). The shape block is the same
  # center-weighted norm of the change in f. A change e in log a moves total
  # variance by about 2e at every z, as a change 2e of f would, which costs
  # 4 e^2 sum(omega) in that norm; the level weight is 100 times that, so
  # the repair moves shapes and leaves the interpolated ATM variance nearly
  # untouched. With the level held, its weight is never used.
  block = np.zeros((1 + family.size, 1 + family.size))
  block[0, 0] = 400 * omega.sum()
  block[1:, 1:] = H.T @ H + 1e-10 * np.eye(H.shape[1])
  metric = np.broadcast_to(block, (slices + 2, *block.shape))
  fixed = np.r_[True, np.zeros(slices, bool), True]

  def linear_tails(i, a, shape, side=None):
    # The least change of f, in that norm, that makes both outward slopes
    # in k linear in time between the fitted slices of gap i; with side
    # (0 left, 1 right), that one only, the other outward slope held.
    target = (
      (1 - u)[:, None] * P[i, 0] * (G @ P[i, 1:])
      + u[:, None] * P[i + 1, 0] * (G @ P[i + 1, 1:])
    ) / a[:, None]
    slope = shape @ G.T
    if side is not None:
      target[:, 1 - side] = slope[:, 1 - side]
    return np.c_[a, shape + (target - slope) @ K.T]

  def inserted(i):
    a = np.sqrt((1 - u) * P[i, 0] ** 2 + u * P[i + 1, 0] ** 2)
    shape = (1 - u)[:, None] * P[i, 1:] + u[:, None] * P[i + 1, 1:]
    return t[i] + u * (t[i + 1] - t[i]), linear_tails(i, a, shape)

  def repaired(i, q):
    """Candidates for gap i after a repair, and the steps it took."""
    x = np.r_[P[i : i + 1], q, P[i + 1 : i + 2]]
    x[:, 0] = np.log(x[:, 0])
    try:
      with np.errstate(over="raise", invalid="raise", divide="raise"):
        y, steps = repair(
          family, x, metric, fixed=fixed, fixed_level=fixed_level
        )
    except (
      ValueError,
      RuntimeError,
      np.linalg.LinAlgError,
      FloatingPointError,
    ):
      return (), -1
    if not steps:
      return (), 0
    # The float tail-order rows need a margin that tied fitted tails leave
    # no room for, so the repair can tilt the wings. Also offer the repaired
    # slices with their tails made linear in time again: both, then one
    # side at a time, which keeps the repair's tilt of the other wing (it
    # may be what fixed a calendar crossing there).
    a, shape = np.exp(y[1:-1, 0]), y[1:-1, 1:]
    options = [linear_tails(i, a, shape, side) for side in (None, 0, 1)]
    return (np.c_[a, shape], *options), steps

  def gap(i, q):
    ti = candidates[i][0]
    return Surface(
      (t[i], *ti, t[i + 1]),
      tuple(map(tuple, np.r_[P[i : i + 1], q, P[i + 1 : i + 2]])),
      family,
    )

  gaps = range(len(t) - 1)
  candidates = [inserted(i) for i in gaps]
  # Expiries a few ulps apart leave no room for slices: rounding can put
  # the inserted times on an expiry or out of order. Such gaps keep the
  # plain blend.
  checks = {
    i: "spacing"
    for i in gaps
    if not (np.diff(np.r_[t[i], candidates[i][0], t[i + 1]]) > 0).all()
  }

  def rows(ok):
    T, Q = [t[:1]], [P[:1]]
    for i in gaps:
      if i in ok:
        T.append(candidates[i][0]), Q.append(candidates[i][1])
      T.append(t[i + 1 : i + 2]), Q.append(P[i + 1 : i + 2])
    return np.concatenate(T), np.concatenate(Q)

  def build(ok):
    T, Q = rows(ok)
    return Surface(tuple(T), tuple(map(tuple, Q)), family)

  def result(ok, repairs):
    rejected = tuple(sorted(checks))
    return Refined(
      build(ok),
      surface.times,
      rejected,
      tuple(checks[i] for i in rejected),
      tuple(repairs),
    )

  t0 = _lap(trace, "insert_ms", t0)
  if trace is not None:
    trace.update(inserted=rows(set(gaps) - set(checks)))
    trace.update(gaps=len(gaps), spacing=len(checks), failing=0, rescued=0)
    t0 = time.perf_counter()
  try:
    out = result(set(gaps) - set(checks), [0] * len(gaps))
  except Rejected:
    t0 = _lap(trace, "certify_inserted_ms", t0)
  else:
    _lap(trace, "certify_inserted_ms", t0)
    if trace is not None:
      trace.update(inserted_certified=True, blend=len(out.rejected))
    return out
  # Repair only the gaps whose interpolated slices fail: the float
  # constraints are stricter than the certificate (a margin, no
  # subdivision), and repairing slices that already pass would only move
  # them.
  ok, repairs = set(), [0] * len(gaps)
  failing = rescued = 0
  for i in gaps:
    if i in checks:
      continue
    try:
      gap(i, candidates[i][1])
    except Rejected as e:
      checks[i] = e.check
    else:
      ok.add(i)
      t0 = _lap(trace, "certify_inserted_ms", t0)
      continue
    t0 = _lap(trace, "certify_inserted_ms", t0)
    failing += 1
    options, repairs[i] = repaired(i, candidates[i][1])
    t0 = _lap(trace, "gap_repair_ms", t0)
    for q in options:
      try:
        gap(i, q)
      except Rejected as e:
        checks[i] = e.check
        continue
      del checks[i]
      candidates[i] = (candidates[i][0], q)
      ok.add(i)
      rescued += 1
      break
    t0 = _lap(trace, "gap_certify_ms", t0)
  out = result(ok, repairs)
  _lap(trace, "gap_certify_ms", t0)
  if trace is not None:
    trace.update(inserted_certified=False, blend=len(out.rejected))
    trace.update(failing=failing, rescued=rescued)
  return out
