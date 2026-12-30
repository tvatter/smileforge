"""The audit of a surface from outside: where it has an arbitrage, where it
has no local volatility, and what its violations are worth.

It evaluates a surface (stages.drafts), fitted to all quotes, at 801
log-strikes, out to six ATM standard deviations of the longest expiry (at most
|k| = 2.5). This is evidence on a grid: a violation is one of the evaluated
function, but passing proves nothing between the points. The record has:

- the number of points, at the expiries and, for a certified surface, halfway
  between them, that violate by more than TOL a condition on the normalized
  calls c = C / (D F)
  in x = K / F: bounds, (1 - x)^+ <= c <= 1; slope, in [-1, 0]; convexity;
  calendar, no smaller at the next date. And, at the expiries, those without
  a positive total variance (variance). A surface with any is flagged;
- the strikes without a local volatility, whose square is d_t w / g. However
  the slices are joined in time, there is none at some date where w <= 0 or
  g < 0 at an expiry, or where w falls from one expiry to the next. Counted
  (local, out of strikes) between the outermost quotes of the expiry, or of
  both;
- for a certified surface, the strikes where the local volatility is above
  four times the implied one, halfway between two expiries and between the
  outermost quotes of both (above4, out of gaps); and the cells between two
  knots whose density the certificate could not settle in floating point and
  proved in integers (exact_cells, out of cells);
- the largest value of a butterfly and of a calendar inversion over its
  trading cost, a half-spread per option, that of the nearest quote of its
  expiry: over all strikes (butterfly, inversion), and between the outermost
  quotes (*_quoted), beyond which nothing trades. An inversion is short one
  option of an expiry and long as many of the next as have the same
  discounted forward;
- for a certified surface, the strikes where its slices, joined halfway by
  the usual rule (total variance linear in time at equal strike), have a
  negative density: over all strikes (usual), and between the outermost quotes
  of both expiries (usual_quoted, out of gaps);
- bound, the largest -k w' between the end knots, which the averages along
  rays need below 24.
"""

import numpy as np

from smileforge import Surface
from smileforge.exact import _exact, _form
from smileforge.filter import proven

from . import black
from .stages import variance

TOL = 1e-10  # in units of normalized calls and of their slopes
ZERO = 1e-8  # in units of w and g: the tolerance of CVI's solver


def audit(s, prep):
  p, e = np.asarray(s.times), np.searchsorted(prep.T, s.times)
  end = np.clip(6 * np.nanmax(prep.sigma_star * np.sqrt(prep.T)), 0.25, 2.5)
  k = np.linspace(-end, end, 801)
  x = np.exp(k)
  w, w1, w2 = variance(s, k)
  certified = isinstance(s, Surface)
  T = np.sort(np.r_[p, (p[1:] + p[:-1]) / 2]) if certified else p
  # The intrinsic value where there is no volatility.
  C = np.array([black.call(k, t * s.iv(t, k) ** 2) for t in T])
  slope = np.diff(C) / np.diff(x)
  convexity = -np.diff(slope)
  excess = dict(
    bounds=np.maximum(np.maximum(1 - x, 0) - C, C - 1),
    slope=np.maximum(slope, -1 - slope),
    convexity=convexity,
    calendar=C[:-1] - C[1:],
  )
  r: dict[str, float] = {c: (v > TOL).sum() for c, v in excess.items()}
  r["variance"] = int((w <= 0).sum())
  r["flagged"] = any(r.values())

  half, quoted = map(np.array, zip(*(quotes(prep, i, k) for i in e)))
  both = quoted[1:] & quoted[:-1]
  none = quoted & ((w <= 0) | (density(k, w, w1, w2) < -ZERO))
  r["local"] = int(none.sum() + (both & (w[1:] < w[:-1] - ZERO)).sum())
  r["strikes"], r["gaps"] = int(quoted.sum() + both.sum()), int(both.sum())
  if certified:
    halfway = [(x[1:] + x[:-1]) / 2 for x in (w, w1, w2)]
    bad = density(k, *halfway) < -ZERO
    r["usual"], r["usual_quoted"] = int(bad.sum()), int((bad & both).sum())
    r["above4"] = int(sum(above(s, i, k[q]).sum() for i, q in enumerate(both)))
    spline = _exact(s.family)
    clear = [proven(spline, *_form(spline, row)) for row in s.parameters]
    r["cells"], r["exact_cells"] = (
      np.size(clear),
      np.size(clear) - np.sum(clear),
    )

  unit = prep.scale[e][:, None]
  own = np.searchsorted(T, p)  # the expiries among the dates
  c = C[own]
  y = np.where(w > 0, unit * c, np.nan)
  n = unit[:-1] / unit[1:]
  ratio = (y[:-1] - n * y[1:]) / (half[:-1] + n * half[1:])
  ratio[c[:-1] - c[1:] <= TOL] = 0
  bent = np.flatnonzero((convexity[own] > TOL).any(axis=1))
  for name, one, two in (("", True, True), ("_quoted", quoted, both)):
    at = one & (w > 0)
    r["butterfly" + name] = max(
      (worst_ratio(x[at[i]], y[i, at[i]], half[i, at[i]]) for i in bent),
      default=0.0,
    )
    r["inversion" + name] = float(np.nanmax(np.where(two, ratio, 0), initial=0))

  z = np.linspace(s.family.knots[0], s.family.knots[-1], 4001)
  a, b = np.split(np.asarray(s.parameters), [1], axis=1)
  r["bound"] = float((-a * a * z * (b @ s.family.at(z)[1].T)).max())
  return r


def density(k, w, w1, w2):
  """Gatheral and Jacquier's factor g of the density, from the total variance
  and its first two derivatives in k."""
  with np.errstate(divide="ignore", invalid="ignore"):
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 1 / 4) + w2 / 2


def above(s, i, k, times=4):
  """Where the local volatility of s, halfway between its expiries i and
  i + 1, is above `times` the implied one, by central differences."""
  t0, t1 = s.times[i : i + 2]
  t, d = (t0 + t1) / 2, 1e-4 * (t1 - t0)

  def w(t, k):
    return t * s.iv(t, k) ** 2

  h = 1e-3 * np.sqrt(w(t, 0.0))
  lo, mid, hi = (w(t, k + u) for u in (-h, 0.0, h))
  g = density(k, mid, (hi - lo) / (2 * h), (hi - 2 * mid + lo) / h**2)
  return (w(t + d, k) - w(t - d, k)) / (2 * d) > times**2 * mid / t * g


def quotes(prep, e, k):
  """The half-spread of the quote of expiry e nearest to each k, and whether
  k lies between its outermost quotes."""
  t = prep.t[prep.t.e.to_numpy() == e]
  at, half = t.k.to_numpy(), (t.ask - t.bid).to_numpy() / 2
  near = np.abs(at[:, None] - k).argmin(axis=0)
  return half[near], (k >= at.min()) & (k <= at.max())


def envelope(x, y):
  """Indices of the vertices of the lower convex envelope of (x, y), x
  increasing."""
  v = []
  for q in range(len(x)):
    while len(v) > 1:
      l, m = v[-2:]
      if (y[m] - y[l]) * (x[q] - x[l]) < (y[q] - y[l]) * (x[m] - x[l]):
        break
      v.pop()  # m is on or above the chord from l to q
    v.append(q)
  return np.array(v)


def worst_ratio(x, y, h):
  """The largest value over cost of a butterfly on any three of the strikes
  x, with calls y and half-spreads h: lam = (x_r - x_q) / (x_r - x_l) calls at
  x_l and 1 - lam at x_r, short one at x_q, are worth less than zero by the
  height of y_q above the chord. This ratio exceeds rho if and only if
  y - rho h at the middle strike is above the chord of y + rho h: each step
  moves rho to the ratio of the butterfly furthest above, and none is left at
  the largest ratio (Dinkelbach's method)."""
  rho = 0.0
  while len(x) > 2:
    v = envelope(x, y + rho * h)
    d = y - rho * h - np.interp(x, x[v], (y + rho * h)[v])
    q = int(d.argmax())
    if d[q] <= 0:
      break
    l, r = v[v < q][-1], v[v > q][0]
    lam = (x[r] - x[q]) / (x[r] - x[l])
    gap = y[q] - lam * y[l] - (1 - lam) * y[r]
    new = float(gap / (lam * h[l] + h[q] + (1 - lam) * h[r]))
    if new <= rho:
      break
    rho = new
  return rho
