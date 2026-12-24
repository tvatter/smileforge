"""What is measured on a fit, on a repair and on the surface that follows."""

import time
from typing import Any

import numpy as np

from smileforge import Rejected, Surface, certify
from smileforge.insert import insert

from ..benchmark import black
from ..benchmark.diagnose import gj, quotes, variance, worst_ratio
from .engine import mend, release

REGIONS = ("quoted", "knots", "wing")
# Violations smaller than these are not counted: g has no unit and is about
# 1 at the money; calendar spreads are relative to the later variance.
G_TOL, CAL_TOL = 1e-9, 1e-9


def dense(fam, per_cell=40, wing=3.0):
  """Points of z that see every cell from inside and both wings."""
  z = np.array(fam.knots)
  u = (np.arange(per_cell) + 0.5) / per_cell
  u = np.r_[1e-9, u, 1 - 1e-9]
  inner = (z[:-1, None] + np.diff(z)[:, None] * u).ravel()
  out = np.geomspace(1 + 1e-9, wing, 25)
  return np.r_[(z[0] * out)[::-1], inner, z[-1] * out]


def violations(prep, f):
  """Which conditions the slices of f violate, where, and by how much.

  Regions: between the lowest and highest quote of the expiry (of both
  expiries for a calendar pair), from there to the end knots, beyond them.
  Sizes in price are ratios to the cost of trading the violation, one
  half-spread per option (benchmark/diagnose.py)."""
  fam, rows, times = f.family, f.rows, f.times
  w, a, n = variance(fam, rows), rows[:, 0], len(rows)
  z = dense(fam)
  e = np.array([int(np.abs(prep.T - t).argmin()) for t in times])
  t = prep.t[prep.train]
  span = t.groupby("e").k.agg(["min", "max"])
  lo, hi = span["min"].to_numpy(), span["max"].to_numpy()
  at = {int(q): j for j, q in enumerate(span.index)}
  lo = np.array([lo[at[int(q)]] for q in e])
  hi = np.array([hi[at[int(q)]] for q in e])
  z0, z1 = fam.knots[0], fam.knots[-1]
  r: dict[str, Any] = {f"g_{c}": 0 for c in REGIONS} | {
    f"cal_{c}": 0 for c in REGIONS
  }
  worst_g = dict.fromkeys(REGIONS, 0.0)
  worst_c = dict.fromkeys(REGIONS, 0.0)
  r["nonpositive"] = r["lee"] = r["falling"] = r["crossed_slopes"] = 0
  bf, bfq, cal, calq = [0.0], [0.0], [0.0], [0.0]
  slopes, bad = np.zeros((n, 2)), np.zeros(n, bool)
  for i in range(n):
    k = a[i] * z
    W, W1, W2 = w(i, k)
    g = gj(k, W, W1, W2)
    where = {
      "quoted": (k >= lo[i]) & (k <= hi[i]),
      "wing": (z < z0) | (z > z1),
    }
    where["knots"] = ~where["quoted"] & ~where["wing"]
    for c, m in where.items():
      v = g[m].min(initial=np.inf)
      r[f"g_{c}"] += v < -G_TOL
      bad[i] |= v < -G_TOL
      worst_g[c] = min(worst_g[c], max(v, -1e3))
    r["nonpositive"] += (W <= 0).any()
    slopes[i] = -W1[0], W1[-1]
    r["falling"] += int((slopes[i] < 0).sum())
    r["lee"] += int((slopes[i] >= 2).sum())
    prem = prep.scale[e[i]]
    near = quotes_of(prep, e[i], k)
    s = W > 0
    if (g[s] < -G_TOL).any():
      y = black.call(k[s], W[s]) * prem
      bf.append(worst_ratio(np.exp(k[s]), y, near[s]))
      m = s & where["quoted"]
      if m.sum() > 2:
        bfq.append(
          worst_ratio(np.exp(k[m]), black.call(k[m], W[m]) * prem, near[m])
        )
    if i + 1 == n:
      continue
    k = np.sort(np.r_[k, a[i + 1] * z])
    l, u = w(i, k)[0], w(i + 1, k)[0]
    q = (k >= max(lo[i], lo[i + 1])) & (k <= min(hi[i], hi[i + 1]))
    out = (k < max(a[i], a[i + 1]) * z0) | (k > max(a[i], a[i + 1]) * z1)
    d = (u - l) / np.maximum(np.abs(u), 1e-12)
    for c, m in (("quoted", q), ("wing", out & ~q), ("knots", ~q & ~out)):
      v = d[m].min(initial=np.inf)
      r[f"cal_{c}"] += v < -CAL_TOL
      worst_c[c] = min(worst_c[c], max(v, -1e3))
    m = (l > 0) & (u > 0)
    if (d[m] < -CAL_TOL).any():
      one, two = prem, prep.scale[e[i + 1]]
      D = (black.call(k[m], l[m]) - black.call(k[m], u[m])) * one
      cost = quotes_of(prep, e[i], k[m])
      cost = cost + one / two * quotes_of(prep, e[i + 1], k[m])
      cal.append(float((D / cost).max()))
      calq.append(float((D / cost)[q[m]].max(initial=0.0)))
  r["crossed_slopes"] = int((np.diff(slopes, axis=0) < 0).sum())
  r = {c: int(v) for c, v in r.items()}
  r.update({f"worst_g_{c}": float(v) for c, v in worst_g.items()})
  r.update({f"worst_cal_{c}": float(v) for c, v in worst_c.items()})
  r.update(
    slices=n,
    bad_slices=int(bad.sum()),
    butterfly=max(bf),
    butterfly_quoted=max(bfq),
    calendar=max(cal),
    calendar_quoted=max(calq),
    max_slope=float(slopes.max()),
    min_slope=float(slopes.min()),
    max_param=float(np.abs(rows[:, 1:]).max()),
  )
  return r


def quotes_of(prep, e, k):
  """Half-spread (premium units) of the quote of expiry e nearest to k."""
  return quotes(prep, e, k)[0]


def residuals(prep, f, x):
  """IV residuals at the training quotes in half-spreads, first order."""
  t = prep.t[prep.train]
  t = t[np.isfinite(t.mid_iv.to_numpy()) & t["T"].isin(f.times)]
  i = np.searchsorted(f.times, t["T"].to_numpy())
  a = np.exp(x[i, 0])
  B = f.family.at(t.k.to_numpy() / a)[0]
  y = a**2 * (f.family.constant + np.einsum("ij,ij->i", B, x[i, 1:]))
  iv = t.mid_iv.to_numpy()
  T = t["T"].to_numpy()
  return (y - T * iv**2) / (2 * T * iv * t.err.to_numpy())


def proved(f, x):
  """Whether rows certify: "" or the check that fails."""
  r = x.copy()
  r[:, 0] = np.exp(r[:, 0])
  try:
    certify(f.family, r)
  except Rejected as exc:
    return exc.check
  return ""


def movement(prep, f, y, hold):
  """How far a repair moved the slices."""
  r0, r1 = residuals(prep, f, f.x), residuals(prep, f, y)
  d = np.abs(r1 - r0)
  out = dict(
    move_mean=float(d.mean()),
    move_p95=float(np.quantile(d, 0.95)),
    move_max=float(d.max()),
    dist0=float(np.maximum(np.abs(r0) - 1, 0).mean()),
    dist1=float(np.maximum(np.abs(r1) - 1, 0).mean()),
    param_move=float(np.abs(y - f.x)[:, 1:].max()),
    level_move=float(np.abs(y - f.x)[:, 0].max()),
  )
  fam = f.family
  for c, z in (("put", fam.knots[0]), ("call", fam.knots[-1])):
    # Relative change of the implied volatility at the end knot.
    a = np.exp(f.x[:, 0])
    k = a * z

    def var(x, k=k):
      b = np.exp(x[:, 0])
      B = fam.at(k / b)[0]
      return b**2 * (fam.constant + np.einsum("ij,ij->i", B, x[:, 1:]))

    with np.errstate(invalid="ignore", divide="ignore"):
      q = np.abs(np.sqrt(np.maximum(var(y), 0) / var(f.x)) - 1)
    q = np.where(np.isfinite(q), q, np.inf)
    out[f"end_{c}_median"] = float(np.median(q))
    out[f"end_{c}_max"] = float(q.max())
  v = y - f.x
  out["cost"] = float(quadratic(f, v)) / len(r0)
  return out


def quadratic(f, v):
  """Half of v' M v in the full Hessian of the fit: to second order, what
  the move costs the objective."""
  s = 0.5 * np.einsum("ij,ijk,ik->", v, f.hess, v)
  if len(v) > 1:
    d = f.s[1:, None] * v[1:] - f.s[:-1, None] * v[:-1]
    s += 0.5 * np.einsum("ij,ijk,ik->", d, f.C, d)
  return s


def repaired(
  prep, f, kind="hessian", hold=False, damping=True, budget=60, limit=30.0
):
  """Repair, certify, insert: the record of one variant, and the rows."""
  t0 = time.perf_counter()
  first, y, steps, solved, message, damp = mend(
    f, kind, hold, budget, limit, damping
  )
  ms = 1e3 * (time.perf_counter() - t0)
  r = dict(repair_ms=ms, repair_steps=steps, solved=solved, message=message)
  r["damp"] = float(damp)
  final = proved(f, y)
  r["ok_any"] = final == ""
  if steps <= 10:
    r["ok"], r["check"] = final == "", final
  else:
    r["check"] = proved(f, first) if first is not None else "none"
    r["ok"] = r["check"] == ""
  good = first if r["ok"] and steps > 10 else y
  if r["ok_any"] or r["ok"]:
    r.update(movement(prep, f, good, hold))
    rows = good.copy()
    rows[:, 0] = np.exp(rows[:, 0])
    try:
      ins = insert(Surface(f.times, rows, f.family), 4, bool(hold))
      r["blend"], r["gaps"] = len(ins.rejected), len(f.times) - 1
    except Exception as exc:
      r["insert_error"] = f"{type(exc).__name__}: {exc}"[:80]
  return r, good


__all__ = ["movement", "proved", "release", "repaired", "violations"]
