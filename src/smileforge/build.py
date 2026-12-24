"""From fitted slices to a certified surface, for any spline family.

The three operations in sequence: certify the slices, or repair them
together and certify them again; insert slices between the expiries and
certify them, or repair and certify the gaps that fail (`insert`). What
certifies is never repaired. `fit_lscw` and `fit_cvi` are a fit followed by
this sequence.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .exact import Rejected
from .family import family_of
from .insert import Inserted, _count, _lap, insert
from .repair import _checked, _logged, _measured, _proposal
from .surface import Surface


@dataclass(frozen=True)
class Built:
  surface: Surface  # published: with inserted slices unless slices=0
  fitted: Surface  # the slices at the expiries only (surface if slices=0)
  repairs: int  # repair steps on those slices, 0 if they certify as given
  insertion: Inserted | None  # None if slices=0


@dataclass(frozen=True)
class Result(Built):
  """What a fit returns. The errors are those of the fitted slices at the
  quotes with a mid IV, in units of the quote's IV error."""

  steps: int  # Gauss-Newton steps (fit_lscw) or passes (fit_cvi)
  iv_rmse: float
  within_error: float
  max_error_units: float


def build_surface(
  times, rows, family, metric=None, fixed_level=False, slices=4, trace=None
):
  """Certified surface from slices fitted by any method.

  rows are the slices [level, shape] at the expiries `times`, of a spline
  family (or of the natural spline on a knot grid). They are certified,
  and only if they fail repaired together and certified again: slices that
  certify are published as they are. Then `slices` slices are inserted
  between each pair of expiries and certified, with a repair of the gaps
  that fail (`insert`; 0 keeps the plain blend between the expiries).

  metric and fixed_level are those of `repair`: what a move of the fitted
  slices costs, best the Hessian of the fit's objective, by default the
  center-weighted norm of the shape that `insert` uses; and whether the
  levels are data, which both repairs then hold.

  Returns Built(surface, fitted, repairs, insertion): the surface, the
  certified slices at the expiries, the repair steps they took and the
  report of `insert` (None if slices=0). Raises Rejected if the repaired
  slices fail the certificate, which can happen: a slice that runs off where
  there are no quotes may be beyond repair. A gap that fails keeps the plain
  blend, and the report lists it.

  trace, a dict, records for benchmarks the wall time (ms) of the
  certificate of the slices as given (certify_fitted_ms) and, if it rejects
  them, of their repair and second certificate (repair_ms and
  certify_repaired_ms), then insert's; and the family, the expiries (times),
  the rows as given (fitted), the check that rejects them, "" if they
  certify (fitted_check), the rows after the repair, if any (repaired), and
  its steps (repairs). It changes no result."""
  family = family_of(family)
  rows = _checked(family, rows)
  return _build(
    times, rows, _logged(rows), family, metric, fixed_level, slices, trace
  )


@contextmanager
def _timed(trace, key):
  t0 = time.perf_counter()
  try:
    yield
  finally:
    _lap(trace, key, t0)


def _build(times, rows, x, family, metric, fixed_level, slices, trace):
  """build_surface, given also x, the rows with log levels (_proposal)."""
  slices = _count(slices)
  # Before the certificate: a wrong argument is an error even if the slices
  # need no repair.
  metric = _measured(family, x.shape, metric, fixed_level=fixed_level)
  if trace is not None:
    trace.update(times=np.array(times), fitted=rows, family=family)
  fitted, check, repairs = None, "", 0
  with _timed(trace, "certify_fitted_ms"):
    try:
      fitted = Surface(times, rows, family)
    except Rejected as e:
      check = e.check
  if trace is not None:
    trace.update(fitted_check=check)
  if fitted is None:
    with _timed(trace, "repair_ms"):
      rows, repairs = _proposal(
        family, rows, x, metric, fixed_level=fixed_level
      )
  if trace is not None:
    trace.update(repaired=rows, repairs=repairs)
  if fitted is None:
    with _timed(trace, "certify_repaired_ms"):
      fitted = Surface(times, rows, family)
  insertion = insert(fitted, slices, fixed_level, trace) if slices else None
  surface = insertion.surface if insertion else fitted
  return Built(surface, fitted, repairs, insertion)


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


def _result(built, steps, idx, t, k, iv, err):
  """The Result of a fit: built with the errors of its fitted slices at
  quotes [t, k, iv, err] of the expiries idx."""
  s = built.fitted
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
