"""Two fits that are not LSCW's, as Fit objects for the same measures: CVI
(with and without its constraints) and fast-vollib's tensor P-spline."""

import numpy as np
from scipy.interpolate import BSpline

from smileforge import Clamped
from smileforge.cvi import _knots, _Program, _quotes

from .engine import Fit, Spec


def _as_fit(name, times, family, a, theta, hess):
  x = np.c_[np.log(a), theta]
  n, d = x.shape
  return Fit(
    Spec(name=name, level="sigma", family="clamped"),
    times,
    family,
    x,
    hess,
    np.zeros((n - 1, d, d)),
    np.ones(n),
    dict(knots=len(family.knots), own=a),
  )


def cvi(name, t, constraints="all", passes=2):
  """fit_cvi's fit (cvi.py) on the training quotes t of a Prepared.
  constraints: "all"; "none" drops positivity, calendar order, slopes and
  density, and keeps the objective and f'' = 0 at the end knots."""
  rows = np.c_[t["T"], t.k, t.mid_iv, t.iv_bid, t.iv_ask]
  T, k, mid, bid, ask = _quotes(rows)
  times, e = np.unique(T, return_inverse=True)
  n, seen = len(times), np.isfinite(mid)
  at = [seen & (e == j) for j in range(n)]
  anchor = np.array([np.interp(0.0, k[i], mid[i]) for i in at])
  a = anchor * np.sqrt(times)
  z = k / a[e]
  family = Clamped(np.asarray(_knots(z, 15), float))
  f = np.array([mid, bid, ask]) ** 2 / anchor[e] ** 2
  program = _Program(family, a, e, z, f, 20, 0.05)
  if constraints == "none":
    knots = np.array(family.knots)
    rows_kept = 2 * n + 2 * n * (len(knots) - 1) + len(program.excess[2])
    program.A = program.A[:rows_kept]
    program.b = program.b[:rows_kept]
    passes = 1
  _, weights = program.solve()
  for _ in range(passes - 1):
    _, weights = program.solve(weights)
  return _as_fit(name, times, family, a, weights, program.metric(weights))


def _interior(sample, count, lo, hi):
  """fast-vollib's interior knots: quantiles, else even."""
  q = np.quantile(sample, np.linspace(0, 1, count + 2)[1:-1])
  q = q[(q > lo) & (q < hi)]
  if len(q) != count or (count > 1 and not (np.diff(q) > 0).all()):
    q = np.linspace(lo, hi, count + 2)[1:-1]
  return q


def tensor(name, t, smoothing=1e-6, unit=1024):
  """fast-vollib 0.2.51's SplineSurfaceCalibrator at its defaults, as the
  benchmark ran it: least squares on w(k, T), weights 1 / error^2 scaled to
  mean one, cubic B-splines in k (six interior knots at quantiles of the
  pooled strikes) times cubic B-splines in T (as many as expiries), second
  differences of the coefficients penalized in both directions. Its slices
  at the expiries are cubic splines in k on common knots. unit rounds the
  knots (None: as the package has them)."""
  k, T = t.k.to_numpy(), t["T"].to_numpy()
  w = T * t.mid_iv.to_numpy() ** 2
  wt = 1 / (2 * T * t.mid_iv.to_numpy() * t.err.to_numpy()) ** 2
  wt = wt / wt.mean()
  times = np.unique(T)
  lo, hi = k.min(), k.max()
  ki = _interior(k, 6, lo, hi)
  if unit:
    lo, hi = np.floor(lo * unit) / unit, np.ceil(hi * unit) / unit
    ki = np.unique(np.round(ki * unit) / unit)
  kk = np.r_[[lo] * 4, ki, [hi] * 4]
  dt = min(3, len(times) - 1)
  ti = _interior(times, max(0, len(times) - dt - 1), times[0], times[-1])
  tt = np.r_[[times[0]] * (dt + 1), ti, [times[-1]] * (dt + 1)]
  X = BSpline.design_matrix(k, kk, 3).toarray()
  Y = BSpline.design_matrix(T, tt, dt).toarray()
  nk, nt = X.shape[1], Y.shape[1]
  root = np.sqrt(wt)
  A = [(X[:, :, None] * Y[:, None, :]).reshape(len(k), -1) * root[:, None]]
  b = [root * w]
  for op in (
    np.kron(np.diff(np.eye(nk), 2, axis=0), np.eye(nt)),
    np.kron(np.eye(nk), np.diff(np.eye(nt), 2, axis=0)),
  ):
    A.append(np.sqrt(smoothing) * op)
    b.append(np.zeros(len(op)))
  c = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
  at = BSpline.design_matrix(times, tt, dt).toarray()
  theta = at @ c.reshape(nk, nt).T
  family = Clamped(np.r_[lo, ki, hi])
  n, p = len(times), nk
  idx = np.searchsorted(times, T)
  D = np.diff(np.eye(nk), 2, axis=0)
  hess = np.zeros((n, p + 1, p + 1))
  hess[:, 0, 0] = 1
  scale = 1 / (2 * T * t.mid_iv.to_numpy() * t.err.to_numpy()) ** 2
  for i in range(n):
    m = idx == i
    H = X[m].T @ (scale[m, None] * X[m])
    H += smoothing * scale.mean() * D.T @ D
    hess[i, 1:, 1:] = H + 1e-9 * np.trace(H) * np.eye(p)
  f = _as_fit(name, times, family, np.ones(n), theta, hess)
  f.info["own"] = np.sqrt(
    [np.interp(0.0, k[idx == i], w[idx == i]) for i in range(n)]
  )
  return f
