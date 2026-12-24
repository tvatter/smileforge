"""One fitter and one repair whose ingredients can be switched one by one.

`fit(spec, ...)` minimizes, over the slices of a spline family,

  sum rho(u_q) + 1/2 sum |x_i - center|^2_P + 1/2 sum rough_i int f_i''^2
    + 1/2 sum |s_i+1 b_i+1 - s_i b_i|^2_C,

with u_q the residual in total variance over the error of the quote. With
the defaults of Spec it is LSCW's objective, and `fit` then agrees with
smileforge.fit_lscw (tests in check.py). The options replace each
ingredient, down to a penalized spline fitted expiry by expiry.

`mend` is smileforge's repair (its rows of constraints and its projection)
with the options that `repair` does not have: any number of steps, a metric
that couples the expiries while the levels are held, and a trace.
"""

import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from scipy.linalg import (
  cho_solve_banded,
  cholesky_banded,
  solve_triangular,
)
from scipy.optimize import nnls

from smileforge import Clamped
from smileforge.exact import basis_coefficients
from smileforge.family import Natural, basis
from smileforge.fit import _central, coverage_grid
from smileforge.repair import PAD, _cuts, center_metric


@dataclass(frozen=True, slots=True)
class FreeNatural:
  """The natural spline of Natural, with f(0) a parameter: f = f0 + sum
  beta_r phi_r in LSCW's basis. For levels that are data."""

  knots: tuple[float, ...]
  constant: ClassVar[int] = 0

  @property
  def size(self):
    return len(self.knots)

  def names(self):
    return ("level", "f0", *Natural(self.knots).names()[1:])

  def at(self, z, second=False):
    out = basis(self.knots).at(np.asarray(z, float), second)
    lead = [np.ones, np.zeros, np.zeros]
    return tuple(
      np.concatenate([o((*b.shape[:-1], 1)), b], axis=-1)
      for o, b in zip(lead, out)
    )

  def exact(self):
    return _free_exact(self.knots)


@lru_cache(maxsize=64)
def _free_exact(knots):
  g, ticks, div, rows = basis_coefficients(knots)
  return (
    g,
    ticks,
    div,
    tuple((div if j % 4 == 0 else 0, *r) for j, r in enumerate(rows)),
  )


@dataclass(frozen=True)
class Spec:
  name: str = "lscw"
  # Normalization z = k / a: "free" (a = ATM total sd, a parameter),
  # "sigma" (a = sigma* sqrt T, data), "rootT" (one sigma for every expiry),
  # "raw" (one a for every expiry: knots fixed in k).
  level: str = "free"
  family: str = "natural"  # or "clamped" (cubic B-spline, C1 ends)
  knots: str = "double:0.5"  # double:h, dense:h, even:n, asinh:n
  prior_level: float = 0.15
  prior_shape: float = 3.0
  prior_basis: str = "lscw"  # the coordinates in which priors are iid: lscw,
  term_basis: str = "lscw"  # or "values" (knot values of f)
  rough: float | str = 3.0  # sd, or "gcv" (per expiry)
  penalty: str = "f2"  # int f''^2, or "diff" (B-spline second differences)
  # Units of the roughness: "own", f'' squared over z = k / a_i with a_i the
  # expiry's own level, whatever the knots; "common", over k / a0.
  rough_units: str = "own"
  gcv_floor: float = -8.0
  term: float = 0.35
  huber: float = 3.0
  weights: str = "spread"  # or "flat": the median IV error of the surface
  steps: int = 200  # Gauss-Newton budget (LSCW's default is 6)
  damp_shape: float = 1.0
  min_quotes: int = 5
  # Repair.
  metric: str = "hessian"  # "block" (its diagonal blocks), "center", "sd"
  hold: bool = False  # hold the levels (always so when they are data)
  release: bool = False  # LSCW fit, then level held as data and f(0) free

  def but(self, name, **kw):
    return replace(self, name=name, **kw)


@dataclass
class Fit:
  spec: Spec
  times: np.ndarray
  family: Any
  x: np.ndarray  # log level, parameters
  hess: np.ndarray  # per slice, without the coupling
  C: np.ndarray  # coupling precision per gap, in parameter coordinates
  s: np.ndarray  # scale of the parameters in the coupling
  info: dict = field(default_factory=dict)

  @property
  def rows(self):
    r = self.x.copy()
    r[:, 0] = np.exp(r[:, 0])
    return r


def _asinh_grid(lo, hi, n):
  """About n knots evenly spaced in asinh(z), symmetric next to 0, that
  reach lo and hi."""
  u, v = np.arcsinh(-lo), np.arcsinh(hi)
  d = (u + v) / (n - 1)
  left = max(2, int(np.ceil(u / d - 1e-9)))
  right = max(2, int(np.ceil(v / d - 1e-9)))
  q = np.sinh(d * np.arange(-left, right + 1))
  q[0], q[-1] = min(lo, q[1] * 1.2), max(hi, q[-2] * 1.2)
  return q


def _even_grid(lo, hi, n):
  d = (hi - lo) / (n - 1)
  left = max(2, int(np.ceil(-lo / d - 1e-9)))
  right = max(2, int(np.ceil(hi / d - 1e-9)))
  return d * np.arange(-left, right + 1)


def _round(q, unit=64):
  """Dyadic knots: the certificate's integers grow with denominators."""
  q = np.asarray(q, float)
  r = np.round(q * unit) / unit
  r[0], r[-1] = np.floor(q[0] * unit) / unit, np.ceil(q[-1] * unit) / unit
  return tuple(np.unique(r))


def _doubling(h, lo, hi, cap=None):
  """0, +-h, doubling to the first knots that cover [lo, hi]."""

  def side(e):
    out = [h, 2 * h]
    while out[-1] < e and (cap is None or out[-1] < cap):
      out.append(2 * out[-1])
    return out

  return (*(-v for v in side(-lo)[::-1]), 0.0, *side(hi))


def grid(spec, rows, z):
  """The shared knots, in units of the level, for quotes at z = k / a."""
  kind, arg = spec.knots.split(":")
  lo, hi = min(z.min(), -1.0), max(z.max(), 1.0)
  if kind in ("double", "dense"):
    h = float(arg)
    # Under one level, the coverage grid of the rows' own z means nothing.
    raw = spec.level == "raw"
    q = _doubling(h, lo, hi) if raw else coverage_grid(rows, h)
    if kind == "dense":
      q = np.sort(np.r_[q, (np.array(q[1:]) + np.array(q[:-1])) / 2])
    return tuple(map(float, q))
  n = int(arg)
  q = _even_grid(lo, hi, n) if kind == "even" else _asinh_grid(lo, hi, n)
  return _round(q)


def _rough(family):
  """int f''^2 over the knots as a matrix on the parameters (f'' is linear
  on each cell: Simpson's rule on its square is exact)."""
  z = np.array(family.knots)
  h = np.diff(z)
  eps = 1e-9 * h
  a = family.at(z[:-1] + eps, second=True)[2]
  b = family.at(z[1:] - eps, second=True)[2]
  m = (a + b) / 2
  w = (h / 6)[:, None, None]

  def sq(u):
    return u[:, :, None] * u[:, None, :]

  return (w * (sq(a) + 4 * sq(m) + sq(b))).sum(0)


def _lscw_map(family):
  """Matrix from the parameters to LSCW's shape parameters (skew, curvature
  and wing slopes read off the knot values), f(0) excluded."""
  z = np.array(family.knots)
  o = int(np.flatnonzero(z == 0)[0])
  V = family.at(z)[0]
  h = z[o + 1]
  out = [(V[o + 1] - V[o - 1]) / (2 * h)]
  out += [(V[o + 1] - 2 * V[o] + V[o - 1]) / h**2]
  out += [(V[j - 1] - V[j]) / (z[j] - z[j - 1]) for j in range(o - 1, 0, -1)]
  out += [
    (V[j + 1] - V[j]) / (z[j + 1] - z[j]) for j in range(o + 1, len(z) - 1)
  ]
  return np.array(out)


def _values_map(family):
  """Matrix to the changes f(z_j) - f(0) at the knots but 0."""
  z = np.array(family.knots)
  V = family.at(z)[0]
  o = int(np.flatnonzero(z == 0)[0])
  return np.delete(V - V[o], o, axis=0)


def _band(blocks, C, s):
  """Lower band of the block tridiagonal normal matrix: blocks plus the
  coupling sum_i |s_i+1 x_i+1 - s_i x_i|^2_C_i."""
  n, d = blocks.shape[:2]
  H = blocks.copy()
  if n > 1:
    H[:-1] += s[:-1, None, None] ** 2 * C
    H[1:] += s[1:, None, None] ** 2 * C
  band = np.zeros((2 * d, n, d))
  for off in range(d):
    band[off, :, : d - off] = np.diagonal(H, -off, 1, 2)
  if n > 1:
    # Entry (i+1, p; i, q) sits at offset d + p - q of column (i, q).
    E = -(s[1:] * s[:-1])[:, None, None] * C
    for p in range(d):
      for q in range(d):
        band[d + p - q, :-1, q] += E[:, p, q]
  return band.reshape(2 * d, n * d)


def _pull(x, C, s):
  """Gradient of the coupling."""
  g = np.zeros_like(x)
  if len(x) > 1:
    d = np.einsum("ijk,ik->ij", C, s[1:, None] * x[1:] - s[:-1, None] * x[:-1])
    g[1:] += s[1:, None] * d
    g[:-1] -= s[:-1, None] * d
  return g


def _gcv(X, y, w, R, floor):
  """Smoothing weight of one expiry by generalized cross-validation."""
  G = X.T @ (w[:, None] * X)
  b = X.T @ (w * y)
  s0 = np.trace(G) / max(np.trace(R), 1e-300)
  best = np.inf, s0
  for l in s0 * 10.0 ** np.arange(floor, 3, 0.5):
    M = G + l * R + 1e-11 * np.trace(G) * np.eye(len(G))
    c = np.linalg.solve(M, b)
    edf = np.trace(np.linalg.solve(M, G))
    r = len(y) * (w * (y - X @ c) ** 2).sum() / max(len(y) - edf, 1e-3) ** 2
    if r < best[0]:
      best = r, l
  return best[1]


def fit(spec, rows):
  """Fit rows [T, k, IV, IV error] as spec says."""
  t0 = time.perf_counter()
  rows = np.asarray(rows, float)
  rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
  T, count = np.unique(rows[:, 0], return_counts=True)
  rows = rows[np.isin(rows[:, 0], T[count >= spec.min_quotes])]
  t, k, iv, e = rows.T
  times, split, idx = np.unique(t, return_index=True, return_inverse=True)
  n = len(times)
  ends = np.r_[split[1:], len(t)]
  if spec.weights == "flat":
    e = np.full_like(e, np.median(e))
  w, err = t * iv**2, 2 * t * iv * e
  own = np.sqrt(_central(t, k, w))  # sigma* sqrt T
  free = spec.level == "free"
  if spec.level in ("free", "sigma"):
    a0 = own
  elif spec.level == "rootT":
    a0 = np.sqrt(times) * np.exp(np.mean(np.log(own / np.sqrt(times))))
  else:  # one level: the smallest, so that h resolves the shortest smile
    a0 = np.full(n, own.min())
  knots = grid(spec, rows, k / a0[idx])
  if spec.family == "clamped":
    fam: Any = Clamped(knots)
  elif free:
    fam = Natural(knots)
  else:
    fam = FreeNatural(tuple(map(float, knots)))
  p = fam.size
  d = 1 + p
  # In units of the expiry's own smile, f = (own / a0)^2 F(z a0 / own): the
  # factors that carry shape scales from own units to the family's.
  q = own / a0
  units = {"lscw": _lscw_map, "values": _values_map}
  L, V = units[spec.prior_basis](fam), units[spec.term_basis](fam)

  # Start and centers: a flat smile at the central variance.
  x = np.zeros((n, d))
  x[:, 0] = np.log(a0)
  if not free:
    # f = 1: every B-spline weight is one, or f(0) = 1 and nothing else.
    flat = np.ones(p) if spec.family == "clamped" else np.eye(p)[0]
    x[:, 1:] = q[:, None] ** 2 * flat
  center = x.copy()

  # Priors. Without them, a weight far below any quote's keeps the system
  # definite.
  P = np.zeros((n, d, d))
  slope = 1 / (spec.prior_shape * q)  # shape parameters are slopes of f
  P[:, 1:, 1:] = slope[:, None, None] ** 2 * (L.T @ L)
  f0 = fam.at(np.zeros(1))[0][0]
  if free:
    P[:, 0, 0] = 1 / spec.prior_level**2
  else:
    P[:, 0, 0] = 1
    P[:, 1:, 1:] += np.outer(f0, f0) / (
      (2 * spec.prior_level * q**2)[:, None, None] ** 2
    )

  # Roughness, in units of the expiry's own smile by default.
  if spec.penalty == "diff":
    D = np.diff(np.eye(p), 2, axis=0)
    R = D.T @ D
  else:
    R = _rough(fam)
  if spec.rough == "gcv":
    lam = np.zeros(n)
    for i, (l, r) in enumerate(zip(split, ends)):
      X = fam.at(k[l:r] / a0[i])[0]
      y = w[l:r] / a0[i] ** 2
      sd = err[l:r] / a0[i] ** 2
      if free:  # shape alone, at the level of the start
        X, y = X, y - 1
      lam[i] = _gcv(X, y, 1 / sd**2, R, spec.gcv_floor)
  else:
    lam = np.full(n, 1 / float(spec.rough) ** 2)
    if spec.rough_units == "own":
      # int F''(z)^2 dz = int f''(y)^2 dy a0 / own, y = k / a0.
      lam = lam / q
  P[:, 1:, 1:] += lam[:, None, None] * R

  # Coupling of consecutive shapes, in units of the expiries' own smiles
  # when the level is common (rates of total variance).
  C = np.zeros((n - 1, d, d))
  if np.isfinite(spec.term):
    prec = 1 / (spec.term**2 * np.diff(times))
    # Under a common level, slopes of w / own^2 in k / a0 scale as 1 / q.
    if spec.level not in ("free", "sigma"):
      prec = prec * q[1:] * q[:-1]
    C[:, 1:, 1:] = prec[:, None, None] * (V.T @ V)
  s = np.ones(n) if spec.level in ("free", "sigma") else 1 / q**2

  huber = spec.huber
  done = False
  it = 0
  big = 0.0
  for it in range(1, spec.steps + 1):  # noqa: B007 (read after the loop)
    a = np.exp(x[idx, 0])
    z = k / a
    B, B1 = fam.at(z)
    f = fam.constant + np.einsum("ij,ij->i", B, x[idx, 1:])
    g = np.einsum("ij,ij->i", B1, x[idx, 1:])
    u = (a * a * f - w) / err
    lead = (2 * f - z * g) if free else np.zeros_like(f)
    J = np.column_stack([lead, B]) * (a * a / err)[:, None]
    wt = huber / np.maximum(huber, abs(u))
    Y = wt[:, None] * J
    hess = np.stack([Y[l:r].T @ J[l:r] for l, r in zip(split, ends)]) + P
    # The roughness pulls to a straight line, not to the center; the center
    # is itself straight, so one formula serves both.
    grad = np.add.reduceat(Y * u[:, None], split, axis=0)
    grad += np.einsum("ijk,ik->ij", P, x - center) + _pull(x, C, s)
    U = cholesky_banded(_band(hess, C, s), lower=True)
    step = cho_solve_banded((U, True), grad.ravel()).reshape(n, d)
    big = abs(step).max()
    if free:
      damp = np.maximum(abs(step[:, 0]) / 0.2, 1)
      damp = np.maximum(damp, abs(step[:, 1:]).max(1) / spec.damp_shape)
      step = step / damp[:, None]
    x = x - step
    if big < 2e-7 * max(1.0, abs(x[:, 1:]).max()):
      done = True
      break
  info = dict(
    fit_ms=1e3 * (time.perf_counter() - t0),
    steps=it,
    converged=done,
    last_step=float(big),
    rough_sd=1 / np.sqrt(np.maximum(lam * q, 1e-300)),  # in own units
    own=own,
    knots=len(knots),
  )
  return Fit(spec, times, fam, x, hess, C, s, info)


def release(f, rows):
  """The slices of a fit with free levels as slices with levels as data and
  f(0) free (the same functions), with the Hessian of the same objective in
  the new coordinates, the prior of the level now on f(0)."""
  spec = f.spec
  rows = np.asarray(rows, float)
  rows = rows[np.isin(rows[:, 0], f.times)]
  rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
  t, k, iv, e = rows.T
  idx = np.searchsorted(f.times, t)
  err = 2 * t * iv * e
  fam = FreeNatural(f.family.knots)
  n, d = f.x.shape
  x = np.c_[f.x[:, :1], np.ones(n), f.x[:, 1:]]
  a = np.exp(x[idx, 0])
  B = fam.at(k / a)[0]
  u = (a * a * np.einsum("ij,ij->i", B, x[idx, 1:]) - t * iv**2) / err
  wt = spec.huber / np.maximum(spec.huber, abs(u))
  J = B * (a * a / err)[:, None]
  H = np.zeros((n, d + 1, d + 1))
  H[:, 0, 0] = 1
  H[:, 1, 1] = 1 / (2 * spec.prior_level) ** 2
  L = _lscw_map(fam)
  H[:, 1:, 1:] += L.T @ L / spec.prior_shape**2
  H[:, 1:, 1:] += _rough(fam) * np.mean(1 / np.asarray(f.info["rough_sd"]) ** 2)
  for i in range(n):
    m = idx == i
    H[i, 1:, 1:] += J[m].T @ (wt[m, None] * J[m])
  C = np.zeros((n - 1, d + 1, d + 1))
  C[:, 2:, 2:] = f.C[:, 1:, 1:]
  return Fit(spec, f.times, fam, x, H, C, f.s, dict(f.info))


def metric(f, kind):
  """The band Cholesky factor of a repair metric."""
  n, d = f.x.shape
  zero = np.zeros_like(f.C)
  if kind == "hessian":
    return f.hess, f.C, f.s
  if kind == "block":  # the diagonal blocks of the coupled Hessian
    H = f.hess.copy()
    if n > 1:
      H[:-1] += f.s[:-1, None, None] ** 2 * f.C
      H[1:] += f.s[1:, None, None] ** 2 * f.C
    return H, zero, f.s
  if kind == "center":  # what repair takes when a fit gives no metric
    return np.repeat(center_metric(f.family)[None], n, 0), zero, f.s
  if kind == "sd":  # that of smileforge.project
    H = np.eye(d) / np.r_[0.01, np.full(d - 1, 0.1)] ** 2
    return np.repeat(H[None], n, 0), zero, f.s
  raise ValueError(kind)


def mend(f, kind="hessian", hold=False, steps=10, limit=30.0, damping=True):
  """smileforge.repair._repair with levels held under any metric, a longer
  budget and a trace: (x after 10 steps, x at the end, steps taken, solved,
  message, largest damping factor). A row is violated below PAD, as there."""
  fam, x = f.family, f.x.copy()
  n, d = x.shape
  H, C, s = metric(f, kind)
  H = H.copy()
  free = np.ones((n, d), bool)
  if hold:
    free[:, 0] = False
    H[:, 0, 1:] = H[:, 1:, 0] = 0
    H[:, 0, 0] = 1
  free = free.ravel()
  U = cholesky_banded(_band(H, C, s), lower=True)
  history: dict = {}
  first = None
  most = 1.0
  t0 = time.perf_counter()
  for it in range(steps + 1):
    if it == 10:
      first = x.copy()
    try:
      with np.errstate(over="raise", invalid="raise", divide="raise"):
        cuts = _cuts(fam, x, PAD, history)
        if cuts is not None and hold:
          A, h = cuts
          A = A * free
          keep = A.any(axis=1)
          cuts = (A[keep], h[keep]) if (h[keep] > 3 * PAD).any() else None
        if cuts is None:
          return first if first is not None else x, x, it, True, "", most
        if it == steps:
          break
        # The time limit never cuts the ten steps that repair has.
        if it >= 10 and time.perf_counter() - t0 > limit:
          return first, x, it, False, "time", most
        A, h = cuts
        if len(h) > 2 * n * d:
          ix = np.argpartition(-h, 2 * n * d)[: 2 * n * d]
          A, h = A[ix], h[ix]
        HA = cho_solve_banded((U, True), A.T).T
        scale = np.sqrt(np.maximum(1e-30, np.sum(A * HA, axis=1)))
        HA /= scale[:, None]
        A = A / scale[:, None]
        h = h / scale
        gram = A @ HA.T
        gram.flat[:: len(h) + 1] += 1e-8
        G = np.linalg.cholesky(gram)
        dual = nnls(
          G.T, solve_triangular(G, h, lower=True), maxiter=10 * len(h)
        )[0]
        step = (HA.T @ dual).reshape(n, d)
        if hold:
          step[:, 0] = 0
        damp = max(
          1.0, np.max(abs(step[:, 0])) / 0.2, np.max(abs(step[:, 1:])) / 0.7
        )
        most = max(most, damp)
        x = x + step / (damp if damping else 1.0)
    except (
      ValueError,
      RuntimeError,
      np.linalg.LinAlgError,
      FloatingPointError,
    ) as exc:
      return first, x, it, False, f"{type(exc).__name__}: {exc}"[:80], most
  return first if first is not None else x, x, steps, False, "budget", most
