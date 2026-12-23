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
  failed check, its witness and the size there in floating point;
- for a wing that fails the lemma, the failed condition (`wing_fail`) and
  the negative mass beyond the end knot (`wing_mass`); per slice and pair,
  the density factor and calendar excess at CVI's constrained strikes and
  on a dense grid of the knot range (`at_points`); CVI's times.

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


def surface(key, max_iter=None, model="CVI", points=None):
  """Fit CVI (or another CVI-family model by name, e.g. CVI+layer) to all
  the quotes of one snapshot and locate its violations; max_iter and
  points, if given, replace the model's number of passes and of strikes
  per discretized constraint."""
  from .__main__ import load
  from .models import CVI, build_models
  from .prep import prepare
  from .run import pillar_sigma

  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  (m,) = build_models(model)
  if max_iter is not None:
    m.max_iter = max_iter
  if points is not None:
    m.points = points
  weights = None
  if type(m).fit is CVI.fit:  # CVI itself: keep its weights
    knots, sl, weights, st = m.calibrate(prep)
    f = m.fitted(knots, sl, weights, st)
  else:
    f = m.fit(prep)
  st = f.status
  r = dict(key=key, ok=bool(f.ok), converged=bool(st.get("converged")))
  r["iterations"] = st.get("iterations")
  r.update({c: st.get(c) for c in ("cvi_total_ms", "solve_ms", "passes")})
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
  r["z_range"] = (lo, hi)
  e = np.abs(prep.T[:, None] - p[None, :]).argmin(axis=0)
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
      q = dict(j=j, side=side, ok=bool(ok), s=float(s), g0=float(g0))
      q.update(g=float(g), k_end=float(kk[0]), days=365 * float(T))
      q["in_grid"] = bool(abs(kk[0]) <= k[-1])
      if not ok:
        q["fail"] = wing_fail(scale[j], ze, v, v1 - v)
        mass, k1, k2, bf = wing_mass(scale[j], ze, v, v1 - v)
        q.update(mass=mass, k1=k1, k2=k2, bf=bf * prep.scale[e[j]])
        q.update(quote(prep, e[j], kk[0]))
      wings.append(q)
  r["wings"] = wings
  r["kmax"] = float(k[-1])
  r["conv_runs"], r["cal_runs"] = runs_of(prep, e, m.points, lo, hi, k, C)
  if weights is not None:
    r["cert"] = certificate(knots, sl, weights)
    r["points"] = at_points(knots, sl, weights, m.points)
  return r


def wing_fail(a, ze, v, m):
  """The first condition of the wing lemma that fails: v (v > 0), slope
  (a m >= 0), lee (a m < 2), Q0 (Q_0 >= 0) or Q1 (Q_1 >= 0 or
  Q_1^2 <= 4 Q_2 Q_0); "" if none."""
  u = 2 * v - abs(ze) * m
  q2 = 4 - (a * m) ** 2
  q1 = 8 * u - (4 + 2 * a * a * v) * m * m
  q0 = 4 * u * u - (4 * v + a * a * v * v) * m * m
  for name, ok in (
    ("v", v > 0),
    ("slope", a * m >= 0),
    ("lee", a * m < 2),
    ("Q0", q0 >= 0),
    ("Q1", q1 >= 0 or q1 * q1 <= 4 * q2 * q0),
  ):
    if not ok:
      return name
  return ""


def wing_mass(a, ze, v, m, n=20001):
  """Along the affine wing beyond end knot ze (scale a, shape value v,
  outward slope m), in floating point: the negative mass of the density
  of k, the strikes k1, k2 that bound the negative density, and the
  normalized 1:-2:1 butterfly on k1, the middle strike in K/F and k2
  (negative: an arbitrage), all NaN if variance reaches zero first."""
  from . import black

  u = np.r_[0.0, np.geomspace(1e-9, 1e3, n)]
  sgn = np.sign(ze)
  k, w = a * (ze + sgn * u), a * a * (v + m * u)
  if not (w > 0).all():
    return (np.nan,) * 4
  wp = sgn * a * m
  g = (1 - k * wp / (2 * w)) ** 2 - wp**2 / 4 * (1 / w + 0.25)
  d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
  dens = g / np.sqrt(2 * np.pi * w) * np.exp(-d2 * d2 / 2)
  neg = np.flatnonzero(dens < 0)
  if not len(neg):
    return 0.0, np.nan, np.nan, 0.0
  mass = -a * np.trapezoid(np.minimum(dens, 0), u)
  k1, k2 = k[neg[0]], k[neg[-1]]
  km = np.log((np.exp(k1) + np.exp(k2)) / 2)
  kb = np.array([k1, km, k2])
  wb = a * a * (v + m * np.abs(kb / a - ze))
  bf = black.otm(kb, wb) @ np.array([1.0, -2.0, 1.0])
  return float(mass), float(k1), float(k2), float(bf)


def shapes(knots, sl, weights):
  """CVI's slices as smileforge rows on Clamped(knots): (family, a,
  theta), and w(i, k), the total variance of slice i and its first two
  derivatives in k, in floating point."""
  from smileforge import Clamped

  fam = Clamped(knots)
  sig = np.array([s.sigma_star for s in sl])
  a = sig * np.sqrt([s.T for s in sl])
  th = np.array([weights[s.T] / s.sigma_star**2 for s in sl])

  def w(i, k):
    v, d1, d2 = fam.at(np.asarray(k, float) / a[i], second=True)
    return a[i] ** 2 * v @ th[i], a[i] * d1 @ th[i], d2 @ th[i]

  return fam, a, th, w


def gj(k, W, W1, W2):
  """Gatheral and Jacquier's density factor g."""
  return (1 - k * W1 / (2 * W)) ** 2 - W1**2 / 4 * (1 / W + 0.25) + W2 / 2


def at_points(knots, sl, weights, points, n=4001):
  """Per slice, the smallest g at CVI's butterfly points and on n points
  of the knot range (with its z); per consecutive pair, the largest
  excess w_i - w_i+1 of total variance at CVI's calendar points (the
  shorter expiry's z) and on n points of the shorter's knot range (with
  its z)."""
  _, a, _, w = shapes(knots, sl, weights)
  lo, hi = knots[0], knots[-1]
  zb = np.linspace(lo, hi, points + 2)[1:-1]
  zc, zd = np.linspace(lo, hi, points), np.linspace(lo, hi, n)
  out: dict[str, list] = dict(g_points=[], g_dense=[], cal_points=[])
  out["cal_dense"] = []
  for i in range(len(sl)):
    gp = gj(a[i] * zb, *w(i, a[i] * zb))
    gd = gj(a[i] * zd, *w(i, a[i] * zd))
    out["g_points"].append(float(gp.min()))
    out["g_dense"].append((float(gd.min()), float(zd[gd.argmin()])))
    if i + 1 < len(sl):
      cp = w(i, a[i] * zc)[0] - w(i + 1, a[i] * zc)[0]
      cd = w(i, a[i] * zd)[0] - w(i + 1, a[i] * zd)[0]
      out["cal_points"].append(float(cp.max()))
      out["cal_dense"].append((float(cd.max()), float(zd[cd.argmax()])))
  return out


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
  from smileforge import Rejected, certify

  fam, a, th, w = shapes(knots, sl, weights)
  try:
    certify(fam, np.c_[a, th])
    return dict(check="")
  except Rejected as exc:
    r: dict[str, Any] = dict(check=exc.check, kind=type(exc).__name__)
    r.update(slice=exc.slice, k=exc.k)
    if exc.slice is None or exc.k is None:
      return r
    i, kw = exc.slice, exc.k

  if r["check"] in ("butterfly", "positivity"):
    W, W1, W2 = w(i, kw)
    r.update(w=float(W), g=float(gj(kw, W, W1, W2)))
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


def diagnose(
  dataset, workers=6, max_iter=None, limit=None, model="CVI", points=None
):
  from .__main__ import ROOT, keys

  ks = keys(dataset)[:limit]
  name = dataset if max_iter is None else f"{dataset}-iter{max_iter}"
  name += "" if model == "CVI" else f"-{model}"
  name += "" if points is None else f"-pts{points}"
  dest = ROOT / "results" / "cvi-diagnosis" / f"{name}.json"
  dest.parent.mkdir(parents=True, exist_ok=True)
  print(f"{len(ks)} snapshots -> {dest}", flush=True)
  jobs = [(q, max_iter, model, points) for q in ks]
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
