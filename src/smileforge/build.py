"""From fitted slices to a certified surface, for any spline family.

The slices are certified, or repaired together and certified again. What
certifies is never repaired. `fit_lscw` and `fit_cvi` are a fit followed by
this sequence.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ._repair import _checked, _logged, _measured, _proposal
from .exact import Rejected
from .family import family_of
from .surface import Surface


@dataclass(frozen=True)
class Built:
  surface: Surface
  repairs: int  # repair steps on the slices, 0 if they certify as given


@dataclass(frozen=True)
class Result(Built):
  """What a fit returns. The errors are those of the surface at the quotes
  with a mid IV, in units of the quote's IV error."""

  steps: int  # Gauss-Newton steps and halvings (fit_lscw), passes (fit_cvi)
  iv_rmse: float
  within_error: float
  max_error_units: float


def build_surface(
  times, rows, family, metric=None, fixed_level=False, trace=None
):
  """Certified surface from slices fitted by any method.

  rows are the slices [level, shape] at the expiries `times`, of a spline
  family (or of the natural spline on a knot grid). They are certified,
  and only if they fail repaired together and certified again: slices that
  certify are published as they are.

  metric and fixed_level are those of `repair`: what a move of the slices
  costs, best the Hessian of the fit's objective, by default a
  center-weighted norm of the shape; and whether the levels are data, which
  the repair then holds. Both are checked even if no repair is needed.

  Returns Built(surface, repairs): the surface and the repair steps that
  its slices took. Raises ValueError for a wrong argument, and Rejected if a
  step of the repair cannot be computed (the check "repair") or if the
  repaired slices fail the certificate, which can happen: a slice that runs
  off where there are no quotes may be beyond repair. The repair does not
  aim at the bound of 24 that two slices or more must meet
  (docs/certificate.md): slices beyond it are refused.

  trace, a dict, records for benchmarks the wall time (ms) of the
  certificate of the slices as given (certify_fitted_ms) and, if it rejects
  them, of their repair and second certificate (repair_ms and
  certify_repaired_ms); and the family, the expiries (times), the rows as
  given (fitted), the check that rejects them, "" if they certify
  (fitted_check), the rows after the repair, if any (repaired), and its
  steps (repairs). It changes no result."""
  family = family_of(family)
  rows = _checked(family, rows)
  return _build(times, rows, _logged(rows), family, metric, fixed_level, trace)


def _lap(trace, key, t0):
  """Record the wall time since t0 (ms) as trace[key], if there is a trace."""
  if trace is not None:
    trace[key] = 1e3 * (time.perf_counter() - t0)


@contextmanager
def _timed(trace, key):
  t0 = time.perf_counter()
  try:
    yield
  finally:
    _lap(trace, key, t0)


def _build(times, rows, x, family, metric, fixed_level, trace):
  """build_surface, given also x, the rows with log levels (_proposal)."""
  # Before the certificate: a wrong argument is an error even if the slices
  # need no repair.
  metric = _measured(family, x.shape, metric, fixed_level)
  if trace is not None:
    trace.update(times=np.array(times), fitted=rows, family=family)
  surface, check, repairs = None, "", 0
  with _timed(trace, "certify_fitted_ms"):
    try:
      surface = Surface(times, rows, family)
    except Rejected as e:
      check = e.check
  if trace is not None:
    trace.update(fitted_check=check)
  if surface is None:
    with _timed(trace, "repair_ms"):
      rows, repairs = _proposal(family, rows, x, metric, fixed_level)
  if trace is not None:
    trace.update(repaired=rows, repairs=repairs)
  if surface is None:
    with _timed(trace, "certify_repaired_ms"):
      surface = Surface(times, rows, family)
  return Built(surface, repairs)


def _central(t, k, w):
  """Central total variance, the ATM a^2, of each expiry.

  t, k and w are the quotes' times, log-moneyness and total variances,
  sorted by (t, k); the result follows np.unique(t). The variance at k = 0
  is interpolated from each expiry's quotes. An expiry quoted on one side
  of the forward only says little about its central variance: its rate
  w/T is interpolated in time from the expiries quoted on both sides, flat
  beyond them. With no such expiry, the nearest quote's variance is kept.
  It is LSCW's start, the scale of coverage_grid and CVI's anchor."""
  times, split = np.unique(t, return_index=True)
  ends = list(zip(split, np.r_[split[1:], len(t)]))
  central = np.array([np.interp(0.0, k[a:b], w[a:b]) for a, b in ends])
  both = np.array([k[a] <= 0 <= k[b - 1] for a, b in ends])
  if both.any():
    rate = np.interp(times, times[both], central[both] / times[both])
    central = np.where(both, central, times * rate)
  return central


def _term_weights(term_sd, times, size):
  """The weights 1 / (term_sd^2 (T_i+1 - T_i)) of the squared changes in
  shape between consecutive expiries, (expiries - 1, size). term_sd
  broadcasts to that shape, and +inf gives 0."""
  # Checked before broadcasting: with one expiry it broadcasts to an empty
  # array, on which any test passes.
  ts = np.asarray(term_sd, float)
  if np.isnan(ts).any() or (ts <= 0).any():
    raise ValueError("Expected positive term scales")
  ts = np.broadcast_to(ts, (len(times) - 1, size))
  return 1 / (ts * np.sqrt(np.diff(times))[:, None]) ** 2


def _result(built, steps, idx, t, k, iv, err):
  """The Result of a fit: built with the errors of its slices at quotes
  [t, k, iv, err] of the expiries idx."""
  s = built.surface
  a, shape = np.split(np.array(s.parameters)[idx], [1], axis=1)
  H = s.family.at(k / a[:, 0])[0]
  f = s.family.constant + np.einsum("ij,ij->i", H, shape)
  residual = a[:, 0] * np.sqrt(f / t) - iv
  return Result(
    **vars(built),
    steps=steps,
    iv_rmse=float(np.mean(residual**2) ** 0.5),
    within_error=float(np.mean(abs(residual) <= err)),
    max_error_units=float(np.max(abs(residual) / err)),
  )
