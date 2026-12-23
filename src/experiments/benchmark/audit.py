"""Common external audit of fitted surfaces in normalized calls.

For any Fitted (experiments.benchmark.models), evaluate c(T, x) = C/(D F) on
one independent grid and test, at every grid time,
- bounds: (1 - x)^+ <= c <= 1,
- slope in x within [-1, 0],
- convexity in x (nondecreasing slopes),
and between consecutive grid times, calendar order c(T2, x) >= c(T1, x) at
fixed x = K/F_T. The grid has 801 log-strikes over |k| <= kmax, with kmax
covering 6 ATM standard deviations of the longest expiry (capped at 2.5), so
it lands between knots and deep in the wings of every model; times are all
pillars plus their midpoints (native interpolation where the model has one,
benchmark interpolation otherwise, as labeled in Fitted). On the benchmark
interpolation, a calendar difference with a midpoint is a fraction (a or
1 - a, the blend weight of Fitted.iv) of the expiry-to-expiry difference.

This is finite-grid evidence. A violation found here is real for the
evaluated function up to the stated tolerance; passing proves nothing
between grid points.
"""

from typing import Any

import numpy as np

from . import black

TOL = 1e-10  # absolute, in normalized-call or slope units


def grid(fitted, sigma, nk=801):
  p = fitted.pillars
  kmax = float(np.clip(6 * np.nanmax(sigma * np.sqrt(p)), 0.25, 2.5))
  k = np.linspace(-kmax, kmax, nk)
  times = np.sort(np.r_[p, (p[1:] + p[:-1]) / 2])
  return times, k


def prices(fitted, sigma):
  """The audit grid and the normalized calls on it, one row per time."""
  times, k = grid(fitted, sigma)
  C = np.full((len(times), len(k)), np.nan)
  for i, T in enumerate(times):
    iv = fitted.iv(T, k)
    C[i] = black.call(k, T * np.asarray(iv) ** 2)
  return times, k, C


def convexity(C, k):
  """Negative mass between neighboring strikes, at k[1:-1]."""
  s = np.diff(C, axis=1) / np.diff(np.exp(k))
  return -np.diff(s, axis=1)


def audit(fitted, sigma, tol=TOL):
  _, k, C = prices(fitted, sigma)
  x = np.exp(k)
  avail = np.isfinite(C)
  out: dict[str, Any] = dict(
    points=int(C.size), unavailable=int((~avail).sum())
  )
  lower = np.maximum(1 - x, 0)
  bad = np.where(avail, np.maximum(lower - C, C - 1), -np.inf)
  out["bounds"] = _summ(bad, tol)
  s = np.diff(C, axis=1) / np.diff(x)
  out["slope"] = _summ(np.maximum(s - 0, -1 - s), tol)
  out["convexity"] = _summ(convexity(C, k), tol)
  out["calendar"] = _summ(C[:-1] - C[1:], tol)
  out["any"] = any(
    out[c]["count"] for c in ("bounds", "slope", "convexity", "calendar")
  )
  return out


def _summ(v, tol):
  v = np.where(np.isfinite(v), v, -np.inf)
  return dict(
    checks=int(np.isfinite(v).sum()),
    count=int((v > tol).sum()),
    worst=float(max(v.max(), 0.0)),
  )
