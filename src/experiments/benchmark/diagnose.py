"""Where the external audit flags CVI, and whether its wings satisfy the
note's wing lemma (lem:wing).

CVI as in its paper (the benchmark's model "CVI") is fitted to all the
quotes of each snapshot, as in `run`, and audited on the same grid
(audit.py). For each fit:

- convexity violations at the expiries, located in z = k / (sigma* sqrt T)
  against the end knots [z_0, z_n] (inside or beyond), with their smallest
  |z| (distance from the money); violations at the midpoints are counted;
- calendar violations between consecutive expiries at fixed K/F, and where
  the largest lies: inside the knots of both expiries, beyond the shorter
  expiry's end knot, or beyond the longer one's only;
- on each wing beyond an end knot, where CVI's variance is affine in z like
  an LSCW wing (w = a^2 f(z), a = sigma* sqrt T): the conditions of the wing
  lemma on the value v, outward slope m and the quadratic Q_2 y^2 + Q_1 y +
  Q_0 of the note's eq. (wing), in floating point, and the smallest density
  factor g = Q / (16 f^2) along the wing;
- whether the solver's linearization passes converged;
- each run of consecutive violating grid points (conv_runs, cal_runs): its
  peak, where it lies against the knots and against CVI's constrained
  strikes (`near`), and its size in premium units against the half-spread
  and tick of the nearest quote (`quote`);
- the exact certificate on CVI's slices as fitted (`certificate`): the
  failed check, its witness and the size there in floating point.

`diagnose` writes one JSON record per snapshot to
$SMILEFORGE_DATA/results/cvi-diagnosis/DATASET.json; `summary` turns them
into one row per data set (cvi_diagnosis.csv in the report directory).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import audit

CHECKS = ("bounds", "slope", "convexity", "calendar")
TOL = audit.TOL
WING_TOL = 1e-10  # g and slope above -WING_TOL: holding up to rounding


def wing(a, ze, v, m):
  """The wing lemma in floating point for scale a, end knot ze, value v and
  outward slope m: (conditions hold, s = a m, g at the knot, min g)."""
  u = 2 * v - abs(ze) * m
  q2 = 4 - (a * m) ** 2
  q1 = 8 * u - (4 + 2 * a * a * v) * m * m
  q0 = 4 * u * u - (4 * v + a * a * v * v) * m * m
  ok = v > 0 and 0 <= a * m < 2 and q0 >= 0
  ok = ok and (q1 >= 0 or q1 * q1 <= 4 * q2 * q0)
  g0 = q0 / (16 * v * v)
  if m <= 0:
    return ok, a * m, g0, g0
  # With t = 1 / f in (0, 1/v], 16 g = c0 + c1 t + c2 t^2.
  c0, c1, c2 = q2, q1 - 2 * q2 * v, q2 * v * v - q1 * v + q0
  ts = [1 / v]
  if c2 > 0 and 0 < -c1 / (2 * c2) < 1 / v:
    ts.append(-c1 / (2 * c2))
  g = min(c0, *(c0 + c1 * t + c2 * t * t for t in ts)) / 16
  return ok, a * m, g0, g


def where(zs, zl, lo, hi):
  """Class of a calendar point at z (shorter expiry) and zl (longer)."""
  if zs < lo or zs > hi:
    return "beyond shorter"
  return "beyond longer only" if zl < lo or zl > hi else "inside"


def surface(key, max_iter=None, model="CVI"):
  """Fit CVI (or another CVI-family model by name, e.g. CVI+layer) to all
  the quotes of one snapshot and locate its violations; max_iter, if
  given, replaces the model's number of passes."""
  from .__main__ import load
  from .models import CVI, build_models
  from .prep import prepare
  from .run import pillar_sigma

  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  (m,) = build_models(model)
  if max_iter is not None:
    m.max_iter = max_iter
  weights = None
  if type(m).fit is CVI.fit:  # CVI itself: keep its weights
    knots, sl, weights, st = m.calibrate(prep)
    f = m.fitted(knots, sl, weights, st)
  else:
    f = m.fit(prep)
  st = f.status
  r = dict(key=key, ok=bool(f.ok), converged=bool(st.get("converged")))
  r["iterations"] = st.get("iterations")
  if not f.ok:
    return r
  sig = pillar_sigma(prep, f)
  a = audit.audit(f, sig)
  r["flagged"] = bool(a["any"])
  r.update({f"{c}_n": a[c]["count"] for c in CHECKS})
  times, k, C = audit.prices(f, sig)
  p = f.pillars
  assert np.allclose(times[::2], p)
  scale = sig * np.sqrt(p)
  lo, hi = st["z_range"]
  conv = audit.convexity(C, k)
  z = k[1:-1][None, :] / scale[:, None]
  bad = conv[::2] > TOL
  zb = z[bad]
  r.update(
    conv_n=int(bad.sum()),
    conv_outside=int(((zb < lo) | (zb > hi)).sum()),
    conv_min_abs_z=float(np.abs(zb).min()) if len(zb) else None,
    conv_mid_n=int((conv[1::2] > TOL).sum()),
  )
  D = C[:-2:2] - C[2::2]  # shorter minus longer expiry, at fixed k
  r["cal_n"] = int((D > TOL).sum())
  if r["cal_n"]:
    j, i = np.unravel_index(np.argmax(D), D.shape)
    r["cal_worst"] = float(D[j, i])
    r["cal_where"] = where(k[i] / scale[j], k[i] / scale[j + 1], lo, hi)
  wings = []
  for j, T in enumerate(p):
    for side, ze in (("put", lo), ("call", hi)):
      kk = scale[j] * np.array([ze, ze + np.sign(ze)])
      v, v1 = T * f.iv(T, kk) ** 2 / scale[j] ** 2
      ok, s, g0, g = wing(scale[j], ze, v, v1 - v)
      wings.append(
        dict(j=j, side=side, ok=bool(ok), s=float(s), g0=float(g0), g=float(g))
      )
  r["wings"] = wings
  e = np.abs(prep.T[:, None] - p[None, :]).argmin(axis=0)
  r["kmax"] = float(k[-1])
  r["conv_runs"], r["cal_runs"] = runs_of(prep, e, m.points, lo, hi, k, C)
  if weights is not None:
    r["cert"] = certificate(knots, sl, weights)
  return r


def runs(v, tol=TOL):
  """Maximal runs of consecutive entries of v above tol: (first, last,
  peak) indices."""
  d = np.diff(np.r_[False, v > tol, False].astype(int))
  ends = np.flatnonzero(d == -1) - 1
  return [
    (int(a), int(b), int(a + np.argmax(v[a : b + 1])))
    for a, b in zip(np.flatnonzero(d == 1), ends)
  ]


def near(kc, lo, hi, k):
  """Whether a constrained strike of kc (evenly spaced) lies in [lo, hi],
  and the distance from k to the nearest one in units of their spacing."""
  at = bool(((kc >= lo) & (kc <= hi)).any())
  return at, float(np.abs(kc - k).min() / (kc[1] - kc[0]))


def quote(prep, e, k):
  """Half-spread and tick (premium units) of the quote of expiry e
  nearest to k, its distance in k, and the quoted range of k."""
  t = prep.t[prep.t.e.to_numpy() == e]
  q = t.iloc[int(np.abs(t.k.to_numpy() - k).argmin())]
  return dict(
    half=float((q.ask - q.bid) / 2),
    tick=float(q.tick),
    dk=float(k - q.k),
    k_quoted=(float(t.k.min()), float(t.k.max())),
  )


def runs_of(prep, e, points, lo, hi, k, C):
  """Runs of convexity violations at every audit time and of calendar
  violations between consecutive expiries (shorter minus longer at fixed
  K/F), located and sized. e maps pillars to the prepared expiries; CVI's
  constrained strikes are its `points` butterfly points strictly inside
  [lo, hi] and its calendar points on [lo, hi], in the shorter expiry's z.
  Sizes: conv, the negative mass between neighboring grid strikes; bf, the
  premium of the butterfly on those three strikes scaled to 1:-2:1 (wings
  dK apart; minus its price); cal, the excess of the shorter call, and
  price, that excess in premium units."""
  T, scale = prep.T[e], prep.sigma_star[e] * np.sqrt(prep.T[e])
  times = np.sort(np.r_[T, (T[1:] + T[:-1]) / 2])
  prem, x = prep.scale[e], np.exp(k)
  conv = audit.convexity(C, k)
  zb = np.linspace(lo, hi, points + 2)[1:-1]
  out = []
  for i in range(len(C)):
    j, mid = i // 2, bool(i % 2)
    for a, b, q in runs(conv[i]):
      c = q + 1  # middle strike of the worst butterfly
      z = k[c] / scale[j]
      days = 365 * float(times[i])
      r: dict[str, Any] = dict(j=j, mid=mid, days=days)
      r.update(k=float(k[c]), z=z, n=b - a + 1, conv=float(conv[i, q]))
      r["inside"] = bool(lo <= z <= hi)
      if mid:  # the two slices at the same strike
        r["z_next"] = k[c] / scale[j + 1]
        r["slices"] = [float(conv[2 * j, q]), float(conv[2 * j + 2, q])]
      else:
        r["at"], r["frac"] = near(zb * scale[j], k[a], k[b + 2], k[c])
        dx = (x[q + 2] - x[q]) / 2
        r.update(
          bf=float(conv[i, q] * dx * prem[j]), dK=float(prep.F[e[j]] * dx)
        )
        r.update(quote(prep, e[j], k[c]))
      out.append(r)
  zc = np.linspace(lo, hi, points)
  D = C[:-2:2] - C[2::2]
  cal = []
  for j in range(len(D)):
    for a, b, q in runs(D[j]):
      zs, zl = k[q] / scale[j], k[q] / scale[j + 1]
      r: dict[str, Any] = dict(j=j, days=365 * float(T[j]))
      r["days_next"] = 365 * float(T[j + 1])
      r.update(k=float(k[q]), z=zs, z_next=zl, n=b - a + 1, cal=float(D[j, q]))
      r["where"] = where(zs, zl, lo, hi)
      bracket = k[max(a - 1, 0)], k[min(b + 1, len(k) - 1)]
      r["at"], r["frac"] = near(zc * scale[j], *bracket, k[q])
      r["price"] = float(D[j, q] * prem[j])
      r["quotes"] = [quote(prep, e[i], k[q]) for i in (j, j + 1)]
      cal.append(r)
  return out, cal


def certificate(knots, sl, weights):
  """The exact certificate on CVI's slices as fitted (smileforge.certify,
  as CVI+layer's cvi_check): the failed check ("" if they certify), its
  kind, slice and witness k, and in floating point at the witness: g for
  butterfly and positivity (GJ's density factor), the total-variance gap
  w_i - w_i-1 for calendar; for tail order, on the witness's side, the
  outward slopes dw/dk of both slices, the gap at the outer end knot and
  the k where the affine wings cross."""
  from smileforge import Clamped, Rejected, certify

  fam = Clamped(knots)
  sig = np.array([s.sigma_star for s in sl])
  a = sig * np.sqrt([s.T for s in sl])
  th = np.array([weights[s.T] / s.sigma_star**2 for s in sl])
  try:
    certify(fam, np.c_[a, th])
    return dict(check="")
  except Rejected as exc:
    r: dict[str, Any] = dict(check=exc.check, kind=type(exc).__name__)
    r.update(slice=exc.slice, k=exc.k)
    if exc.slice is None or exc.k is None:
      return r
    i, kw = exc.slice, exc.k

  def w(i, k):  # total variance of slice i and its k-derivatives
    v, d1, d2 = fam.at(np.asarray(k, float) / a[i], second=True)
    return a[i] ** 2 * v @ th[i], a[i] * d1 @ th[i], d2 @ th[i]

  if r["check"] in ("butterfly", "positivity"):
    W, W1, W2 = w(i, kw)
    g = (1 - kw * W1 / (2 * W)) ** 2 - W1**2 / 4 * (1 / W + 0.25) + W2 / 2
    r.update(w=float(W), g=float(g))
  elif r["check"] == "calendar" and np.isfinite(kw):
    r["gap"] = float(w(i, kw)[0] - w(i - 1, kw)[0])
  elif r["check"] == "tail order":
    sgn = np.sign(kw)
    k0 = sgn * max(a[i - 1], a[i]) * abs(knots[-1 if sgn > 0 else 0])
    (u, du, _), (v, dv, _) = w(i - 1, k0), w(i, k0)
    r.update(slopes=[float(du), float(dv)], gap=float(v - u))
    out = sgn * (dv - du)  # outward slope of the gap, < 0 here
    r["k_cross"] = float(k0 + sgn * (v - u) / -out) if out < 0 else None
  return r


def _surface(args):
  return surface(*args)


def diagnose(dataset, workers=6, max_iter=None, limit=None, model="CVI"):
  from .__main__ import ROOT, keys

  ks = keys(dataset)[:limit]
  name = dataset if max_iter is None else f"{dataset}-iter{max_iter}"
  name += "" if model == "CVI" else f"-{model}"
  dest = ROOT / "results" / "cvi-diagnosis" / f"{name}.json"
  dest.parent.mkdir(parents=True, exist_ok=True)
  print(f"{len(ks)} snapshots -> {dest}", flush=True)
  jobs = [(q, max_iter, model) for q in ks]
  out = []
  with ProcessPoolExecutor(workers) as ex:
    for r in ex.map(_surface, jobs):
      out.append(r)
      print(
        r["key"],
        r.get("flagged"),
        r["iterations"],
        r["converged"],
        flush=True,
      )
  dest.write_text(json.dumps(out, default=float))
  return dest


def summary(path):
  """One row of counts from a stored diagnosis."""
  res = json.loads(Path(path).read_text())
  ok = [r for r in res if r["ok"]]
  cal = [r for r in ok if r["cal_n"]]
  w = pd.DataFrame(
    [
      dict(q, key=r["key"], converged=r["converged"])
      for r in ok
      for q in r["wings"]
    ]
  )
  # The lemma up to rounding: slope in [-WING_TOL, 2), g >= -WING_TOL.
  w["fail"] = (w.g < -WING_TOL) | (w.s < -WING_TOL) | (w.s >= 2)
  wc, wn = w[w.converged], w[~w.converged]
  conv_z = [r["conv_min_abs_z"] for r in ok if r["conv_n"]]

  def worst(x):
    return float(x.g.min()) if len(x) else None

  return dict(
    surfaces=len(res),
    failed=len(res) - len(ok),
    flagged=sum(r["flagged"] for r in ok),
    converged=sum(r["converged"] for r in ok),
    conv_surfaces=sum(r["conv_n"] > 0 for r in ok),
    conv_points=sum(r["conv_n"] for r in ok),
    conv_outside_knots=sum(r["conv_outside"] for r in ok),
    conv_min_abs_z=min(conv_z) if conv_z else None,
    conv_mid_surfaces=sum(r["conv_mid_n"] > 0 for r in ok),
    cal_surfaces=len(cal),
    **{
      f"cal_worst_{c.replace(' ', '_')}": sum(r["cal_where"] == c for r in cal)
      for c in ("inside", "beyond shorter", "beyond longer only")
    },
    wings=len(w),
    wings_lemma_fail=int((~w.ok).sum()),
    wings_fail_tol=int(w.fail.sum()),
    surfaces_fail_tol=w.key[w.fail].nunique(),
    min_slope=float(w.s.min()),
    max_slope=float(w.s.max()),
    converged_wings_lemma_fail=int((~wc.ok).sum()),
    converged_wings_fail_tol=int(wc.fail.sum()),
    worst_g_converged=worst(wc),
    worst_g_not_converged=worst(wn),
  )


def table(results):
  """Summaries of every stored diagnosis, one row per file."""
  d = Path(results) / "cvi-diagnosis"
  rows = {p.stem: summary(p) for p in sorted(d.glob("*.json"))}
  return pd.DataFrame.from_dict(rows, orient="index")
