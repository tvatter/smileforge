"""Earlier SLSQP projection, used only as a benchmark.

Run python -m experiments.replay."""

from math import comb

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

Z = np.array([-3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25])

# Columns are the seven shape parameters. The seven secants from left to right
# imply f(+-h) = 1 +- h*skew + h^2*curv/2 with h = 0.5. Put slopes face outward.
s, c, p1, c1, p2, c2, p3 = np.eye(7)
secants = np.stack([-p3, -p2, -p1, s - 0.25 * c, s + 0.25 * c, c1, c2])
M = np.vstack([np.zeros(7), np.cumsum(np.diff(Z)[:, None] * secants, axis=0)])
M -= M[4].copy()
B = CubicSpline(Z, M, bc_type="natural", axis=0)


def shape(z, beta):
  """f and df/dz on an array (expiries, locations), including affine tails."""
  zc = np.clip(z, Z[0], Z[-1])
  d = np.einsum("nmi,ni->nm", B(zc, 1), beta)
  f = 1 + np.einsum("nmi,ni->nm", B(zc), beta) + (z - zc) * d
  return f, d


def variance(k, params):
  """w and dw/dk. Supply one row of log-forward strikes per expiry."""
  a = params[:, :1]
  f, d = shape(k / a, params[:, 1:])
  return a * a * f, a * d


# Lobatto samples recover *all* Bernstein coefficients of the degree-10
# polynomial. Positivity is imposed on the coefficients, not the samples.
t = (1 - np.cos(np.pi * np.arange(11) / 10)) / 2
z_nodes = Z[:-1, None] + np.diff(Z)[:, None] * t
basis = [B(z_nodes, j) for j in range(3)]
bernstein = np.stack(
  [comb(10, j) * t**j * (1 - t) ** (10 - j) for j in range(11)], axis=1
)
to_coeff = np.linalg.solve(bernstein, np.eye(11)).T


def cubic_controls(x, v, d):
  """Exact Bernstein ordinates on each [x_j, x_{j+1}] given value and
  derivative."""
  h = np.diff(x, axis=-1) / 3
  return np.stack(
    [v[:, :-1], v[:, :-1] + h * d[:, :-1], v[:, 1:] - h * d[:, 1:], v[:, 1:]],
    axis=-1,
  )


def constraints(params):
  """Return dimensionless margins. Require nonnegativity with a small floor."""
  a, beta = params[:, 0], params[:, 1:]
  f, d, dd = [np.einsum("jti,ni->njt", b, beta) for b in basis]
  f += 1
  v, dv = 1 + beta @ M.T, beta @ B(Z, 1).T
  positive = cubic_controls(Z, v, dv)
  # Q = 16*f^2*g, with g the Black density factor.
  q = (
    4 * (2 * f - z_nodes * d) ** 2
    - (4 * f + a[:, None, None] ** 2 * f * f) * d * d
    + 8 * f * f * dd
  )
  butterfly = (q @ to_coeff) / 16

  # On each ray f=A+m*u where u is outward distance from its endpoint.
  # Q(u) is quadratic. Q(0) is already tested. The leading coefficient is
  # m^2*(4-a^2*m^2). The following sufficient condition makes Q'(0) >= 0.
  edge = [0, -1]
  A, m = v[:, edge], dv[:, edge] * [-1, 1]
  slope = a[:, None] * m
  linear = (
    8 * (2 * A - abs(Z[edge]) * m) - (4 + 2 * a[:, None] ** 2 * A) * m * m
  )
  out = dict(
    positive=positive,
    butterfly=butterfly,
    outward=m,
    tail_slope_limit=2 - slope,
    tail_linear=linear / 16,
  )

  if len(a) > 1:
    # Merge in k, split each cell once to reduce conservatism. A duplicate
    # knot just repeats the pointwise inequality on a zero-length interval.
    knots = a[:, None] * Z
    merged = np.sort(np.c_[knots[:-1], np.delete(knots[1:], 4, axis=1)], axis=1)
    k = np.sort(np.c_[merged, (merged[:, 1:] + merged[:, :-1]) / 2], axis=1)
    w0, d0 = variance(k, params[:-1])
    w1, d1 = variance(k, params[1:])
    out["calendar"] = (
      cubic_controls(k, w1 - w0, d1 - d0) / a[1:, None, None] ** 2
    )
    out["tail_order"] = np.diff(slope, axis=0) / a[1:, None]
  return out


def margins(params):
  return np.concatenate([x.ravel() for x in constraints(params).values()])


def project(target, observations=None):
  """Weighted least change in the eight parameters, jointly over expiries.
  Illustrative scales are 1% relative for a and 0.10 for each shape parameter.
  Bounds keep the level positive and within a factor of two of its target.
  Optional observations have one row [expiry index, k, w, standard error of w]
  per quote. For quoted IV s and IV uncertainty ds, a first-order choice is
  w = T*s**2 and error = 2*T*s*ds. Without observations this is a projection.
  """
  target = np.asarray(target, dtype=float)
  if target.ndim != 2 or not len(target) or target.shape[1] != 8:
    raise ValueError("Expected one row of eight parameters per expiry")
  if not np.isfinite(target).all() or (target[:, 0] <= 0).any():
    raise ValueError("All parameters must be finite and all levels positive")
  scale = np.full_like(target, 0.1)
  scale[:, 0] = 0.01 * target[:, 0]

  def decode(x):
    return target + scale * x.reshape(target.shape)

  if observations is not None:
    idx, k, obs, err = np.asarray(observations, dtype=float).T
    if (
      not np.isfinite([idx, k, obs, err]).all()
      or (err <= 0).any()
      or (obs <= 0).any()
      or np.any((idx < 0) | (idx >= len(target)) | (idx % 1 != 0))
    ):
      raise ValueError("Invalid observation")
    idx = idx.astype(int)

  def objective(x):
    value, grad = 0.5 * (x @ x), x.copy()
    if observations is not None:
      a, beta = np.split(decode(x)[idx], [1], axis=1)
      z = k[:, None] / a
      f, d = shape(z, beta)
      residual = ((a * a * f).ravel() - obs) / err
      zc = np.clip(z.ravel(), Z[0], Z[-1])
      phi = B(zc) + (z - zc[:, None]) * B(zc, 1)
      jac = np.c_[a * (2 * f - z * d), a * a * phi]
      np.add.at(
        grad.reshape(target.shape),
        idx,
        (residual / err)[:, None] * jac * scale[idx],
      )
      value += 0.5 * (residual @ residual)
    return value, grad

  def con(x):
    return margins(decode(x)) - 1e-6

  res = minimize(
    objective,
    np.zeros(target.size),
    jac=True,
    constraints={"type": "ineq", "fun": con},
    method="SLSQP",
    bounds=([(-50, 100)] + [(None, None)] * 7) * len(target),
    options={"maxiter": 180, "ftol": 1e-10},
  )
  fitted = decode(res.x)
  slack = margins(fitted)
  if not res.success or not np.isfinite(slack).all() or slack.min() < 5e-7:
    raise RuntimeError(
      f"No verified fit returned. {res.message}, margin {slack.min()}"
    )
  return fitted
