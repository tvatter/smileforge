"""Small local projections in a Gauss-Newton metric. These suggest candidates.
The exact acceptance decision lives in exact.py, independent of this solver.

`repair` is the public one, on rows [level, shape]; `_repair` is the
projection itself, on rows [log level, shape].
"""

from functools import lru_cache, wraps
from math import comb

import numpy as np
from scipy.linalg import cho_solve_banded, solve_triangular
from scipy.optimize import nnls

from .exact import Rejected, _exact
from .family import family_of

# Step budget of repair: projections that need more are left to the caller
# (fit rejects, insert keeps the plain blend if the certificate fails).
STEPS = 10
# Margin of the float constraints: a row is violated when its gap is below
# PAD, and a projection aims at a gap of 4 PAD.
PAD = 2e-7


def _per_family(f):
  """f(family), cached on the family and on its exact coefficients: families
  that compare equal but are not would otherwise share their matrices."""
  cached = lru_cache(maxsize=32)(lambda spline, family: f(family))
  return wraps(f)(lambda family: cached(_exact(family), family))


@_per_family
def _system(family):
  z = np.asarray(family.knots)
  e = np.diff(z)[:, None] / 3
  v, d = family.at(z)
  cubic = np.stack(
    [v[:-1], v[:-1] + e * d[:-1], v[1:] - e * d[1:], v[1:]], axis=1
  )
  # Recover degree-ten Bernstein coefficients from eleven Lobatto samples.
  t = (1 - np.cos(np.arange(11) * np.pi / 10)) / 2
  # Rounding can put a cell's last node just beyond its right knot: beyond
  # the end knot that is the wing, where f'' = 0 whatever the cell's.
  nodes = np.minimum(z[:-1, None] + 3 * e * t, z[1:, None])
  matrix = np.stack(
    [comb(10, j) * t**j * (1 - t) ** (10 - j) for j in range(11)], axis=1
  )
  # Ends where some basis function curves (from the cell side, exactly):
  # there Q at the end knot differs on the wing side, which needs its own
  # row. Never for the natural spline.
  rows = family.exact()[3]
  curved = np.array(
    [any(rows[2]), any(2 * p + 6 * q for p, q in zip(rows[-2], rows[-1]))]
  )
  return (
    curved,
    z,
    v[[0, -1]],
    d[[0, -1]] * np.array([[-1], [1]]),
    cubic,
    nodes,
    np.linalg.inv(matrix),
    *family.at(nodes, second=True),
  )


def _cuts(family, x, pad, history=None):
  """Rows of linearized inequalities in (log a, beta), for slices of the
  spline family (or knot grid, for the natural spline).

  Include local cuts and their active history. A row reads
  A @ step >= 4 * pad - gap, the gap linearized at x."""
  family = family_of(family)
  c = family.constant
  curved, knots, V, M, C, z, T, H, J, K = _system(family)
  n, dim = x.shape
  a, b = np.exp(x[:, 0]), x[:, 1:]
  rows, rhs = [], []
  use = {}

  def active(key, bad):
    use[key] = bad
    if history is None:
      return np.where(bad)
    if key in history:
      history[key] |= bad
    else:
      history[key] = bad.copy()
    return np.where(history[key])

  def add(i, grad, gap, both=False):
    if not len(i):
      return
    A = np.zeros((len(i), n * dim))
    width = dim * (1 + int(both))
    A[np.arange(len(i))[:, None], dim * i[:, None] + np.arange(width)] = grad
    rows.append(A)
    rhs.append(4 * pad - gap)

  # Positive f on every cell, positive outward slopes and a*m < 2.
  pos = c + np.einsum("jti,ni->njt", C, b)
  i, r, t = active("pos", pos < pad)
  if i.size:
    add(i, np.c_[np.zeros(i.size), C[r, t]], pos[i, r, t])
  m = b @ M.T
  s = m * a[:, None]
  i, j = active("m", m < pad)
  if i.size:
    add(i, np.c_[np.zeros(i.size), M[j]], m[i, j])
  i, j = active("lee", 2 - s < pad)
  if i.size:
    add(i, np.c_[-s[i, j], -a[i, None] * M[j]], 2 - s[i, j])
  # Sufficient tail condition Q'(0)/m >= 0. The exact test is less restrictive.
  # Outward signed coordinates of the end knots.
  v, ab = c + b @ V.T, knots[[0, -1]] * [-1, 1]
  tail = v - 0.5 * ab * m - (4 + 2 * a[:, None] ** 2 * v) * m**2 / 16
  i, j = active("tail", tail < pad)
  if i.size:
    dt = (1 - s * s / 8)[i, j, None] * V[j]
    dt -= (0.5 * ab + (4 + 2 * a[:, None] ** 2 * v) * m / 8)[i, j, None] * M[j]
    add(i, np.c_[-(s * s * v)[i, j] / 4, dt], tail[i, j])
  if curved.any():
    # Q_0/16 >= 0: Q/16 at the end knot from the wing side, where f'' = 0.
    # On the cell side it is Q_0/16 + f^2 f''/2, so it needs a row of its
    # own where the basis curves at the end knot.
    w = v - 0.5 * ab * m
    edge = w * w - (4 + a[:, None] ** 2 * v) * v * m * m / 16
    i, j = active("edge", curved & (edge < pad))
    if i.size:
      dv = 2 * w - (4 + 2 * a[:, None] ** 2 * v) * m * m / 16
      dm = -ab * w - (4 + a[:, None] ** 2 * v) * v * m / 8
      grad = dv[i, j, None] * V[j] + dm[i, j, None] * M[j]
      add(i, np.c_[-((s * v)[i, j] ** 2) / 8, grad], edge[i, j])

  # Derivatives of Q/16 in normalized coordinates.
  f, d, dd = [np.einsum("jti,ni->njt", p, b) for p in (H, J, K)]
  f += c
  aa = a[:, None, None] ** 2
  u = 2 * f - z * d
  q = 0.25 * u * u - (4 * f + aa * f * f) * d * d / 16 + 0.5 * f * f * dd
  cert = q @ T.T
  i, r, t = active("q", cert < pad)
  if i.size:
    qf = u - (4 + 2 * aa * f) * d * d / 16 + f * dd
    qd = -0.5 * z * u - (4 * f + aa * f * f) * d / 8
    qdd = 0.5 * f * f
    qa = -aa * f * f * d * d / 8
    grad = sum(
      np.einsum("ij,ij,ijk->ik", T[t], w[i, r], b0[r])
      for w, b0 in ((qf, H), (qd, J), (qdd, K))
    )
    add(i, np.c_[np.sum(T[t] * qa[i, r], axis=1), grad], cert[i, r, t])

  if n > 1:
    # Outward asymptotic slopes must increase with maturity.
    ds = np.diff(s, axis=0)
    i, j = active(
      "slope", np.broadcast_to(np.any(ds < pad * a[1:, None], axis=0), ds.shape)
    )
    if i.size:
      G = np.c_[
        -s[i, j], -a[i, None] * M[j], s[i + 1, j], a[i + 1, None] * M[j]
      ]
      add(i, G / a[i + 1, None], ds[i, j] / a[i + 1], True)
    # Merged breakpoints at fixed k, plus one midpoint subdivision.
    # A knot at zero is at k = 0 on every slice: keep it once.
    scaled = a[:, None] * knots
    zero = np.flatnonzero(knots == 0)
    stack = np.c_[scaled[:-1], np.delete(scaled[1:], zero, axis=1)]
    order = np.argsort(stack, axis=1)
    ks = np.take_along_axis(stack, order, axis=1)
    k = np.empty((n - 1, 2 * ks.shape[1] - 1))
    k[:, ::2] = ks
    k[:, 1::2] = 0.5 * (ks[:, :-1] + ks[:, 1:])
    width = np.diff(k, axis=1) / 3

    def value(a, b):
      z = k / a
      h, j, l = family.at(z, second=True)
      f, d, dd = [np.einsum("nmi,ni->nm", val, b) for val in (h, j, l)]
      f += c
      return a * a * f, a * d, dd, h, j, z, f, d

    l = value(a[:-1, None], b[:-1])
    r = value(a[1:, None], b[1:])
    v, d, dd = (r[j] - l[j] for j in range(3))
    # Value endpoints appear once. All four Bernstein ordinates are covered.
    vals = np.c_[v, v[:, :-1] + width * d[:, :-1], v[:, 1:] - width * d[:, 1:]]
    norm = a[1:] ** 2
    i, j = active("cal", vals < pad * norm[:, None])
    if i.size:
      # Include the movement of breakpoints when either log a changes.
      dk = np.empty((*k.shape, 2))
      dk[:, ::2, 0] = (order < len(knots)) * ks
      dk[:, ::2, 1] = (order >= len(knots)) * ks
      dk[:, 1::2] = (dk[:, :-1:2] + dk[:, 2::2]) * 0.5
      count = k.shape[1]
      side = np.where(j < count, 0, np.where(j < 2 * count - 1, 1, -1))
      m0 = np.where(
        side == 0, j, np.where(side == 1, j - count, j - (2 * count - 1) + 1)
      )
      m1 = m0 + side
      delta = (k[i, m1] - k[i, m0]) / 3

      def differential(data, a):
        _, _, _, h, p, z, f, d = data
        val = np.c_[(2 * f - z * d)[i, m0], h[i, m0]] * a[:, None] ** 2
        der = np.c_[(d - z * data[2])[i, m0], p[i, m0]] * a[:, None]
        return val + delta[:, None] * der

      G = np.c_[-differential(l, a[i]), differential(r, a[i + 1])]
      move = (d[i, m0] + delta * dd[i, m0])[:, None] * dk[i, m0]
      move += d[i, m0, None] * (dk[i, m1] - dk[i, m0]) / 3
      G[:, [0, dim]] += move
      add(i, G / norm[i, None], vals[i, j] / norm[i], True)
  if not rows or not any(m.any() for m in use.values()):
    return None
  return np.vstack(rows), np.concatenate(rhs)


@_per_family
def center_metric(family):
  """A metric in (log level, shape) for a slice that comes without one: the
  squared norm of the change in f on the knot range, weighted towards the
  center.

  A change e in log a moves total variance by about 2e at every z, as a
  change 2e of f would, which costs 4 e^2 sum(omega) in that norm; the level
  weight is 100 times that, so that a repair moves shapes and leaves the
  levels nearly untouched."""
  z = np.linspace(family.knots[0], family.knots[-1], 81)
  omega = np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3
  H = family.at(z)[0] * np.sqrt(omega)[:, None]
  out = np.zeros((1 + family.size, 1 + family.size))
  out[0, 0] = 400 * omega.sum()
  out[1:, 1:] = H.T @ H + 1e-10 * np.eye(H.shape[1])
  out.setflags(write=False)  # shared by every caller
  return out


def _checked(family, rows):
  """A float copy of rows [level, shape] of the family, one per slice."""
  rows = np.array(rows, dtype=float)
  width = 1 + family.size
  if rows.ndim != 2 or not len(rows) or rows.shape[1] != width:
    raise ValueError(
      f"Expected rows [level, shape] of {width} parameters, not an array of "
      f"shape {rows.shape}"
    )
  if (rows[:, 0] <= 0).any() or not np.isfinite(rows).all():
    raise ValueError("Expected finite parameters with positive levels")
  return rows


def _logged(rows):
  out = rows.copy()
  out[:, 0] = np.log(rows[:, 0])
  return out


def _free(shape, metric, fixed, fixed_level):
  """Mask of the coordinates of (slices, 1 + size) rows that may move,
  flat, None if nothing is held; checks the arguments of a repair."""
  n, d = shape
  # A banded factor has its diagonal, positive, in its first row.
  banded = metric.ndim == 2 and metric.shape[1] == n * d
  if metric.shape != (n, d, d) and not (banded and (metric[0] > 0).all()):
    raise ValueError(
      f"Expected a metric of shape {(n, d, d)}, or a lower banded Cholesky "
      f"factor with {n * d} columns, not an array of shape {metric.shape}"
    )
  if not isinstance(fixed_level, (bool, np.bool_)):
    raise TypeError("fixed_level must be a bool")
  if fixed is None and not fixed_level:
    return None
  mask = np.ones((n, d), bool)
  if fixed is not None:
    fixed = np.asarray(fixed, bool)
    if fixed.shape != (n,):
      raise ValueError(
        f"Expected one fixed flag per slice ({n}), not shape {fixed.shape}"
      )
    mask[fixed] = False
  if fixed_level:
    mask[:, 0] = False
  if not mask.all() and metric.ndim != 3:
    raise ValueError("Fixed slices or levels need a per-slice metric")
  return mask.ravel()


def _measured(family, shape, metric, fixed=None, fixed_level=False):
  """The metric of a repair of (slices, 1 + size) rows as an array, the
  default one if it is None, once the family and the arguments of the repair
  are checked: a wrong one is an error, not a repair that fails."""
  _exact(family)
  if metric is None:
    metric = np.repeat(center_metric(family)[None], shape[0], axis=0)
  metric = np.asarray(metric)
  _free(shape, metric, fixed, fixed_level)
  return metric


def _proposal(family, rows, x, metric, fixed=None, fixed_level=False):
  """repair on rows, given also x, the rows with their log levels: a fit in
  log levels passes its own, as log(exp(x)) can differ from x in the last
  bit. The metric is that of _measured."""
  try:
    with np.errstate(over="raise", invalid="raise", divide="raise"):
      y, steps = _repair(family, x, metric, fixed, fixed_level)
      level = np.exp(y[:, 0])
  except (
    ValueError,
    RuntimeError,
    np.linalg.LinAlgError,
    FloatingPointError,
  ) as exc:
    raise Rejected("Could not solve the local projection", "repair") from exc
  # A level that has not moved is returned as it came, not through its log.
  y[:, 0] = np.where(y[:, 0] == x[:, 0], rows[:, 0], level)
  return y, steps


def repair(family, rows, metric=None, fixed=None, fixed_level=False):
  """Move slices the least until they meet the conditions of the
  certificate, linearized and in floating point.

  rows are [level, shape], one per expiry in increasing order, of the spline
  family (or of the natural spline on a knot grid). Returns (rows, steps);
  zero steps means that the rows came back unchanged. The result is a
  proposal: only `certify` or `Surface` says whether it is free of
  arbitrage, and a slice can be beyond repair.

  metric measures the moves in (log level, shape) coordinates: one positive
  definite matrix per slice, an array (slices, 1 + size, 1 + size). The
  Hessian of the fit's objective is the natural choice, as a repair then
  costs the fit the least; None is center_metric, the change in f weighted
  towards the center. A metric that couples the slices is given by its
  banded Cholesky factor (scipy.linalg.cholesky_banded, lower).

  fixed marks slices that must not move, one flag per slice, and
  fixed_level=True holds the level of every slice, for a model whose level
  is data. Both need a metric per slice. Raises Rejected if a projection
  cannot be solved."""
  family = family_of(family)
  rows = _checked(family, rows)
  metric = _measured(family, rows.shape, metric, fixed, fixed_level)
  return _proposal(family, rows, _logged(rows), metric, fixed, fixed_level)


def _repair(family, raw, metric, fixed=None, fixed_level=False):
  """Project onto local tangent halfspaces. A dual NNLS solve works on the
  selected rows. Regularize redundant rows and re-evaluate after each step.

  Rows are [log level, beta] of slices of the spline family (a knot grid
  means the natural spline, family.Natural).

  `fixed` optionally marks slices that must not move. Their rows come back
  unchanged; constraints that involve them and a free slice still apply,
  and constraints on fixed slices alone are left out. `fixed_level=True`
  holds only the level of every slice (as for a family whose level is
  data, not a parameter): the shapes move in the metric restricted to the
  shape. Holding anything needs a per-slice (three-dimensional) metric.
  """
  family = family_of(family)
  x = raw.copy()
  n, d = x.shape
  free = _free(x.shape, metric, fixed, fixed_level)
  if fixed_level:
    # Decouple the held levels in the metric, so that a step on the shape
    # alone stays on the shape: its inverse block is then the inverse of
    # the shape block, the metric restricted to the shape.
    metric = np.array(metric)
    metric[:, 0, 1:] = 0
    metric[:, 1:, 0] = 0
  pad = PAD
  transform = None
  history = {}
  for it in range(STEPS):
    cuts = _cuts(family, x, pad, history)
    if cuts is not None and free is not None:
      # Rows are 4 * pad - gap, and a row is violated when gap < pad. Stop
      # when no row that a free coordinate can move is violated.
      A, h = cuts
      A = A * free
      keep = A.any(axis=1)
      cuts = (A[keep], h[keep]) if (h[keep] > 3 * pad).any() else None
    if cuts is None:
      return x, it
    if transform is None and metric.ndim == 3:
      transform = np.linalg.inv(np.linalg.cholesky(metric)).transpose(0, 2, 1)
    A, h = cuts
    # Cap dense work in pathological cases. Rebuild constraints next step.
    if len(h) > 2 * n * d:
      ix = np.argpartition(-h, 2 * n * d)[: 2 * n * d]
      A, h = A[ix], h[ix]
    if metric.ndim == 2:
      # Cholesky band of the coupled normal equations.
      HA = cho_solve_banded((metric, True), A.T).T
    else:
      # ty cannot match einsum's overloads for these operands.
      U = np.einsum("mni,nij->mnj", A.reshape(-1, n, d), transform)  # ty: ignore[no-matching-overload]
      HA = np.einsum("mnj,nij->mni", U, transform).reshape(-1, n * d)  # ty: ignore[no-matching-overload]
    scale = np.sqrt(np.maximum(1e-30, np.sum(A * HA, axis=1)))
    HA /= scale[:, None]
    A /= scale[:, None]
    h /= scale
    gram = A @ HA.T
    gram.flat[:: len(h) + 1] += 1e-8
    L = np.linalg.cholesky(gram)
    dual = nnls(L.T, solve_triangular(L, h, lower=True), maxiter=10 * len(h))[0]
    step = (HA.T @ dual).reshape(n, d)
    x += step / max(
      1.0, np.max(abs(step[:, 0])) / 0.2, np.max(abs(step[:, 1:])) / 0.7
    )
  return x, STEPS
