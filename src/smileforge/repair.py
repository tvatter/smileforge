"""Small local projections in a Gauss-Newton metric. These suggest candidates.
The exact acceptance decision lives in exact.py, independent of this solver.
"""

from functools import lru_cache
from math import comb

import numpy as np
from scipy.linalg import cho_solve_banded, solve_triangular
from scipy.optimize import nnls

from .surface import basis

# Step budget of repair: projections that need more are left to the caller
# (fit rejects, refine keeps the plain blend if the certificate fails).
STEPS = 10


@lru_cache(maxsize=32)
def _system(grid):
  B = basis(grid)
  z = B.z
  e = np.diff(z)[:, None] / 3
  v, d = B.at(z)
  cubic = np.stack(
    [v[:-1], v[:-1] + e * d[:-1], v[1:] - e * d[1:], v[1:]], axis=1
  )
  # Recover degree-ten Bernstein coefficients from eleven Lobatto samples.
  t = (1 - np.cos(np.arange(11) * np.pi / 10)) / 2
  nodes = z[:-1, None] + 3 * e * t
  matrix = np.stack(
    [comb(10, j) * t**j * (1 - t) ** (10 - j) for j in range(11)], axis=1
  )
  return (
    B,
    v[[0, -1]],
    d[[0, -1]] * np.array([[-1], [1]]),
    cubic,
    nodes,
    np.linalg.inv(matrix),
    *B.at(nodes, second=True),
  )


def _cuts(grid, x, pad, history=None):
  """Rows of linearized inequalities in (log a, beta).

  Include local cuts and their active history."""
  B, V, M, C, z, T, H, J, K = _system(grid)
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
  pos = 1 + np.einsum("jti,ni->njt", C, b)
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
  v, ab = 1 + b @ V.T, abs(B.z[[0, -1]])
  tail = v - 0.5 * ab * m - (4 + 2 * a[:, None] ** 2 * v) * m**2 / 16
  i, j = active("tail", tail < pad)
  if i.size:
    dt = (1 - s * s / 8)[i, j, None] * V[j]
    dt -= (0.5 * ab + (4 + 2 * a[:, None] ** 2 * v) * m / 8)[i, j, None] * M[j]
    add(i, np.c_[-(s * s * v)[i, j] / 4, dt], tail[i, j])

  # Derivatives of Q/16 in normalized coordinates.
  f, d, dd = [np.einsum("jti,ni->njt", p, b) for p in (H, J, K)]
  f += 1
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
    knots = a[:, None] * B.z
    stack = np.c_[knots[:-1], np.delete(knots[1:], grid.index(0), axis=1)]
    order = np.argsort(stack, axis=1)
    ks = np.take_along_axis(stack, order, axis=1)
    k = np.empty((n - 1, 2 * ks.shape[1] - 1))
    k[:, ::2] = ks
    k[:, 1::2] = 0.5 * (ks[:, :-1] + ks[:, 1:])
    width = np.diff(k, axis=1) / 3

    def value(a, b):
      z = k / a
      h, j, l = B.at(z, second=True)
      f, d, dd = [np.einsum("nmi,ni->nm", val, b) for val in (h, j, l)]
      f += 1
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
      dk[:, ::2, 0] = (order < dim) * ks
      dk[:, ::2, 1] = (order >= dim) * ks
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


def repair(grid, raw, metric, fixed=None):
  """Project onto local tangent halfspaces. A dual NNLS solve works on the
  selected rows. Regularize redundant rows and re-evaluate after each step.

  `fixed` optionally marks slices that must not move. Their rows come back
  unchanged; constraints that involve them and a free slice still apply,
  and constraints on fixed slices alone are left out. It needs a
  per-slice (three-dimensional) metric or a callable one.

  metric is a banded Cholesky factor of the coupled normal equations (two
  dimensions), per-slice blocks (three dimensions), or a callable taking
  the rows A to A times the inverse metric (with `fixed`, A is zero on
  the fixed slices, and so must its image be).
  """
  x = raw.copy()
  n, d = x.shape
  free = None
  if fixed is not None:
    fixed = np.asarray(fixed, bool)
    if fixed.shape != (n,) or not (callable(metric) or metric.ndim == 3):
      raise ValueError("Expected one flag per slice and a per-slice metric")
    free = np.repeat(~fixed, d)
  pad = 2e-7
  transform = None
  history = {}
  for it in range(STEPS):
    cuts = _cuts(grid, x, pad, history)
    if cuts is not None and free is not None:
      # Rows are 4 * pad - gap, and a row is violated when gap < pad. Stop
      # when no row that a free slice can move is violated.
      A, h = cuts
      A = A * free
      keep = A.any(axis=1)
      cuts = (A[keep], h[keep]) if (h[keep] > 3 * pad).any() else None
    if cuts is None:
      return x, it
    if transform is None and not callable(metric) and metric.ndim == 3:
      transform = np.linalg.inv(np.linalg.cholesky(metric)).transpose(0, 2, 1)
    A, h = cuts
    # Cap dense work in pathological cases. Rebuild constraints next step.
    if len(h) > 2 * n * d:
      ix = np.argpartition(-h, 2 * n * d)[: 2 * n * d]
      A, h = A[ix], h[ix]
    if callable(metric):
      HA = metric(A)
    elif metric.ndim == 2:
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
