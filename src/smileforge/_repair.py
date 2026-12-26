"""Small local projections in a Gauss-Newton metric. These suggest candidates.
The exact acceptance decision lives in exact.py, independent of this solver.

A step of the repair is the shortest move, in that metric, that meets the
violated conditions of the certificate, linearized where the slices stand: a
least-distance problem, solved by nonnegative least squares (Lawson and
Hanson, 1974, chapter 23).

`repair` is the public one, on rows [level, shape]; `_repair` is the
projection itself, on rows [log level, shape].
"""

from contextlib import suppress
from functools import lru_cache, wraps
from math import comb

import numpy as np
from scipy.linalg.lapack import dtbtrs  # ty: ignore[missing-module-member] (compiled)
from scipy.optimize import nnls

from .exact import Rejected, _exact
from .family import family_of

# Step budget of repair: projections that need more are left to the caller
# (the fits reject if the certificate then fails).
STEPS = 30
# Margin of the float constraints: a row is violated when its gap is below
# PAD, and a projection aims at a gap of 4 PAD. Gaps are in units of f, or of
# its square: a level that is not the ATM one, such as 1, makes f tiny.
PAD = 2e-7
# Violated conditions contradict each other if meeting them all takes a step
# more than REACH times as long as meeting the farthest one.
REACH = 100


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


@_per_family
def _slopes(family):
  """The slope of each basis function between consecutive knots, a row per
  cell. It measures a step in the shape, whatever the family's parameters."""
  z = np.asarray(family.knots)
  return np.diff(family.at(z)[0], axis=0) / np.diff(z)[:, None]


def _cuts(family, x, pad, history):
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
  # The size of f on each slice, 1 for a level near the ATM one, and that of
  # its slope: a smaller f, for a larger level, is steeper by the square root.
  at_knots = c + b @ family.at(np.asarray(family.knots, float))[0].T
  unit = np.clip(np.median(abs(at_knots), axis=1), 1e-12, 1)
  steep = np.sqrt(unit)

  def active(key, bad):
    use[key] = bad
    if key in history:
      history[key] |= bad
    else:
      history[key] = bad.copy()
    return np.where(history[key])

  def add(i, grad, gap, unit, both=False):
    if not len(i):
      return
    grad, gap = grad / unit[i, None], gap / unit[i]
    A = np.zeros((len(i), n * dim))
    width = dim * (1 + int(both))
    A[np.arange(len(i))[:, None], dim * i[:, None] + np.arange(width)] = grad
    rows.append(A)
    rhs.append(4 * pad - gap)

  # Positive f on every cell, positive outward slopes and a*m < 2.
  pos = c + np.einsum("jti,ni->njt", C, b)
  i, r, t = active("pos", pos < pad * unit[:, None, None])
  if i.size:
    add(i, np.c_[np.zeros(i.size), C[r, t]], pos[i, r, t], unit)
  m = b @ M.T
  s = m * a[:, None]
  i, j = active("m", m < pad * steep[:, None])
  if i.size:
    add(i, np.c_[np.zeros(i.size), M[j]], m[i, j], steep)
  i, j = active("lee", 2 - s < pad)
  if i.size:
    add(i, np.c_[-s[i, j], -a[i, None] * M[j]], 2 - s[i, j], np.ones(n))
  # Sufficient tail condition Q'(0)/m >= 0. The exact test is less restrictive.
  # Outward signed coordinates of the end knots.
  v, ab = c + b @ V.T, knots[[0, -1]] * [-1, 1]
  tail = v - 0.5 * ab * m - (4 + 2 * a[:, None] ** 2 * v) * m**2 / 16
  i, j = active("tail", tail < pad * unit[:, None])
  if i.size:
    dt = (1 - s * s / 8)[i, j, None] * V[j]
    dt -= (0.5 * ab + (4 + 2 * a[:, None] ** 2 * v) * m / 8)[i, j, None] * M[j]
    add(i, np.c_[-(s * s * v)[i, j] / 4, dt], tail[i, j], unit)
  if curved.any():
    # Q_0/16 >= 0: Q/16 at the end knot from the wing side, where f'' = 0.
    # On the cell side it is Q_0/16 + f^2 f''/2, so it needs a row of its
    # own where the basis curves at the end knot. A slice free of arbitrage
    # has w > 0: with w |w| for w^2, the row leads there from w < 0 too.
    w = v - 0.5 * ab * m
    edge = w * abs(w) - (4 + a[:, None] ** 2 * v) * v * m * m / 16
    i, j = active("edge", curved & (edge < pad * unit[:, None] ** 2))
    if i.size:
      dv = 2 * abs(w) - (4 + 2 * a[:, None] ** 2 * v) * m * m / 16
      dm = -ab * abs(w) - (4 + a[:, None] ** 2 * v) * v * m / 8
      grad = dv[i, j, None] * V[j] + dm[i, j, None] * M[j]
      add(i, np.c_[-((s * v)[i, j] ** 2) / 8, grad], edge[i, j], unit**2)

  # Derivatives of Q/16 in normalized coordinates.
  f, d, dd = [np.einsum("jti,ni->njt", p, b) for p in (H, J, K)]
  f += c
  aa = a[:, None, None] ** 2
  u = 2 * f - z * d
  q = 0.25 * u * u - (4 * f + aa * f * f) * d * d / 16 + 0.5 * f * f * dd
  cert = q @ T.T
  i, r, t = active("q", cert < pad * unit[:, None, None] ** 2)
  if i.size:
    qf = u - (4 + 2 * aa * f) * d * d / 16 + f * dd
    qd = -0.5 * z * u - (4 * f + aa * f * f) * d / 8
    qdd = 0.5 * f * f
    qa = -aa * f * f * d * d / 8
    grad = sum(
      np.einsum("ij,ij,ijk->ik", T[t], w[i, r], b0[r])
      for w, b0 in ((qf, H), (qd, J), (qdd, K))
    )
    add(i, np.c_[np.sum(T[t] * qa[i, r], axis=1), grad], cert[i, r, t], unit**2)

  if n > 1:
    # Outward asymptotic slopes must increase with maturity.
    ds, size = np.diff(s, axis=0), a[1:] * steep[1:]
    i, j = active(
      "slope",
      np.broadcast_to(np.any(ds < pad * size[:, None], axis=0), ds.shape),
    )
    if i.size:
      G = np.c_[
        -s[i, j], -a[i, None] * M[j], s[i + 1, j], a[i + 1, None] * M[j]
      ]
      add(i, G, ds[i, j], size, True)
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
    size = a[1:] ** 2 * unit[1:]
    i, j = active("cal", vals < pad * size[:, None])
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
      add(i, G, vals[i, j], size, True)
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
  # Gauss-Legendre on every cell: no change of f escapes, however fine or
  # uneven the knots.
  node, weight = np.polynomial.legendre.leggauss(4)
  knots = np.asarray(family.knots, float)
  half = np.diff(knots)[:, None] / 2
  z = (knots[:-1, None] + half * (1 + node)).ravel()
  omega = np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3
  omega *= (half * weight).ravel()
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


def _measured(family, shape, metric, fixed_level):
  """The metric of a repair of (slices, 1 + size) rows as an array, the
  default one if it is None, once the family and the arguments of the repair
  are checked: a wrong one is an error, not a repair that fails."""
  _exact(family)
  n, d = shape
  if metric is None:
    metric = np.repeat(center_metric(family)[None], n, axis=0)
  metric = np.asarray(metric)
  # A banded factor has its diagonal, positive, in its first row.
  banded = metric.ndim == 2 and metric.shape[1] == n * d
  if metric.shape != (n, d, d) and not (banded and (metric[0] > 0).all()):
    raise ValueError(
      f"Expected a metric of shape {(n, d, d)}, or a lower banded Cholesky "
      f"factor with {n * d} columns, not an array of shape {metric.shape}"
    )
  if not np.isfinite(metric).all():
    raise ValueError("Expected a finite metric")
  if not banded:
    gap = np.abs(metric - metric.transpose(0, 2, 1)).max()
    if gap > 1e-8 * np.abs(metric).max():
      raise ValueError("Expected a symmetric metric per slice")
    try:
      # What a held level costs is never used.
      np.linalg.cholesky(metric[:, 1:, 1:] if fixed_level else metric)
    except np.linalg.LinAlgError:
      raise ValueError(
        "The metric of a slice is not positive definite, as where no quote "
        "informs a parameter: add a small multiple of the identity"
      ) from None
  if not isinstance(fixed_level, (bool, np.bool_)):
    raise TypeError("fixed_level must be a bool")
  if fixed_level and banded:
    raise ValueError("Fixed levels need a per-slice metric")
  return metric


def _proposal(family, rows, x, metric, fixed_level):
  """repair on rows, given also x, the rows with their log levels: a fit in
  log levels passes its own, as log(exp(x)) can differ from x in the last
  bit. The metric is that of _measured."""
  try:
    with np.errstate(over="raise", invalid="raise", divide="raise"):
      y, steps = _repair(family, x, metric, fixed_level)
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


def repair(family, rows, metric=None, fixed_level=False):
  """Move slices until they meet the conditions of the certificate, in
  floating point. Each step is the shortest that meets them linearized; the
  sum of several steps need not be the shortest move.

  rows are [level, shape], one per expiry in increasing order, of the spline
  family (or of the natural spline on a knot grid). Returns (rows, steps);
  zero steps means that the rows came back unchanged. The result is a
  proposal: only `certify` or `Surface` says whether it is free of
  arbitrage, and a slice can be beyond repair.

  metric measures the moves in (log level, shape) coordinates: one positive
  definite matrix per slice, an array (slices, 1 + size, 1 + size). The
  Hessian of the fit's objective is the natural choice, as a repair then
  costs the fit the least; where the fit ties the expiries, without this tie,
  which would hold each slice in its place. None is center_metric, the change
  in f weighted towards the center. A metric that couples the slices is given
  by its banded Cholesky factor (scipy.linalg.cholesky_banded, lower).

  fixed_level=True holds the level of every slice, for a model whose level
  is data. It needs a metric per slice. Raises Rejected if a projection
  cannot be solved."""
  family = family_of(family)
  rows = _checked(family, rows)
  metric = _measured(family, rows.shape, metric, fixed_level)
  return _proposal(family, rows, _logged(rows), metric, fixed_level)


def _least(G, h):
  """The shortest y with G' y >= h, by one nonnegative least squares (Lawson
  and Hanson, 1974, chapter 23). If the conditions contradict each other, or
  nearly (REACH), a compromise: the worst of the violated ones (h > 0) alone,
  and each may be missed, at a price."""
  norm = np.sqrt(np.einsum("ij,ij->j", G, G))
  norm[norm == 0] = np.inf  # A condition that no y moves is left out.
  G, h = G / norm, h / norm  # h is now the distance to each condition.
  order, far = np.argsort(-h), h.max()
  within, worst = np.sum(h >= -REACH * far), min(np.sum(h > 0), 2 * len(G))
  for count, slack in ((within, 0), (worst, worst)):
    rows = order[:count]
    b = h[rows] / far
    E = np.vstack([G[:, rows], 1e-2 * np.eye(slack, count), b])
    e = np.zeros(len(E))
    e[-1] = 1
    # The nnls of SciPy 1.13 may not converge, or meet a singular matrix.
    with suppress(RuntimeError, np.linalg.LinAlgError):
      r = E @ nnls(E, e, maxiter=10 * count)[0] - e
      if slack or r[-1] < -1 / REACH**2:
        return -far * r[: len(G)] / r[-1]
  raise RuntimeError("No step found")


def _repair(family, raw, metric, fixed_level=False):
  """Move to the nearest point of the violated conditions, linearized; then
  look again, as the conditions are not linear. The rows of all steps so far
  stay in, so that a step does not undo the ones before. A step is shortened
  if log a would move by more than 0.2, or the slope of f between two
  consecutive knots by more than 2. A step starts from the last point, not
  from raw: this reaches the conditions sooner, and from further away.

  Rows are [log level, beta] of slices of the spline family (a knot grid
  means the natural spline, natural.Natural). The metric is that of
  _measured.

  `fixed_level=True` holds the level of every slice (as for a family whose
  level is data, not a parameter): the shapes move in the metric restricted
  to the shape.
  """
  family = family_of(family)
  x = raw.copy()
  n, d = x.shape
  if fixed_level:
    # Decouple the held levels in the metric, so that a step on the shape
    # alone stays on the shape: its inverse block is then the inverse of
    # the shape block, the metric restricted to the shape.
    metric = np.array(metric)
    metric[:, 0] = metric[:, :, 0] = 0
    metric[:, 0, 0] = 1
  if metric.ndim == 3:
    # With metric = L L', a step s is the point y = L' s of _least's space.
    transform = np.linalg.inv(np.linalg.cholesky(metric)).transpose(0, 2, 1)
  slopes = _slopes(family)
  history = {}
  for it in range(STEPS):
    cuts = _cuts(family, x, PAD, history)
    if cuts is None:
      return x, it
    A, h = cuts
    if fixed_level:
      A[:, ::d] = 0  # The shapes alone move.
    if metric.ndim == 2:
      y = _least(dtbtrs(metric, A.T, uplo="L")[0], h)
      step = dtbtrs(metric, y[:, None], uplo="L", trans="T")[0].reshape(n, d)
    else:
      G = A.reshape(-1, n, d).transpose(1, 0, 2) @ transform
      y = _least(G.transpose(0, 2, 1).reshape(n * d, -1), h)
      step = (transform @ y.reshape(n, d, 1))[..., 0]
    x += step / max(
      1.0,
      np.max(abs(step[:, 0])) / 0.2,
      np.max(abs(step[:, 1:] @ slopes.T)) / 2,
    )
  return x, STEPS
