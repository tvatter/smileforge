"""Where the external audit flags CVI, how large the violations are, and
what the exact certificate and the note's wing lemma (lem:wing) say about
CVI's slices as fitted.

CVI (or another CVI-family model by name) is fitted to all the quotes of
each snapshot, as in `run`, and audited on the same grid (audit.py). For
each fit, `surface` records:

- the audit's counts, and its violations at the expiries in runs of
  consecutive grid strikes: for convexity, the worst butterfly of each run
  as the premium of the 1:-2:1 butterfly on its three grid strikes (wings
  dK apart), and whether the run lies in the last segment before an end
  knot (beyond CVI's outermost butterfly strike); for calendar order, the
  excess of the shorter expiry's call over the longer one's at fixed K/F,
  expiry to expiry, in premium units. Each against the tick and the
  half-spread of the shorter expiry's quote nearest in k. Midpoints are not
  sized: a midpoint blends the calls of its two expiries at fixed K/F with
  one weight, so its violations are fractions of theirs;
- per slice, the smallest density factor g (Gatheral and Jacquier) at
  CVI's butterfly strikes and on a dense scan of the knot range; per pair
  of consecutive expiries, the largest excess of the shorter expiry's total
  variance at CVI's calendar strikes and on a dense scan (`at_points`);
- each wing beyond an end knot, where CVI's variance is affine in z like an
  LSCW wing (w = a^2 f(z), a = sigma* sqrt T): the wing lemma's conditions
  in floating point (`wing`, `wing_fail`);
- the exact certificate (smileforge.certify) of the slices as fitted, as
  CVI+layer's cvi_check: the failed check and, in floating point at its
  witness, the size of the failure (`certificate`).

`diagnose` writes the records of a data set to
$SMILEFORGE_DATA/results/cvi-diagnosis/NAME.json; `table` turns every
stored file into one column of facts (cvi_diagnosis.csv; rows in
`summary`).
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
# A certificate failure whose size at its witness is within this of zero
# (in the check's own units: g, total variance, dw/dk) is at the solver's
# tolerance: Clarabel's default tolerances are 1e-8.
SOLVER_TOL = 1e-8
LEMMA = ("v", "slope", "lee", "Q0", "Q1")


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


def wing_fail(a, ze, v, m):
  """The first condition of the wing lemma that fails (LEMMA: v > 0,
  a m >= 0, a m < 2, Q_0 >= 0, Q_1 >= 0 or Q_1^2 <= 4 Q_2 Q_0), or ""."""
  u = 2 * v - abs(ze) * m
  q2 = 4 - (a * m) ** 2
  q1 = 8 * u - (4 + 2 * a * a * v) * m * m
  q0 = 4 * u * u - (4 * v + a * a * v * v) * m * m
  holds = (v > 0, a * m >= 0, a * m < 2, q0 >= 0)
  holds += (q1 >= 0 or q1 * q1 <= 4 * q2 * q0,)
  return next((c for c, h in zip(LEMMA, holds) if not h), "")


def surface(key, max_iter=None, model="CVI", points=None):
  """Fit CVI (or another CVI-family model by name, e.g. CVI+layer) to all
  the quotes of one snapshot and record its violations (module
  docstring); max_iter and points, if given, replace the model's number
  of passes and of strikes per discretized constraint."""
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
  if not f.ok:
    return r
  sig = pillar_sigma(prep, f)
  a = audit.audit(f, sig)
  r["flagged"] = bool(a["any"])
  r.update({f"{c}_n": a[c]["count"] for c in CHECKS})
  r.update({f"{c}_worst": a[c]["worst"] for c in CHECKS})
  times, k, C = audit.prices(f, sig)
  p = f.pillars
  assert np.allclose(times[::2], p)
  scale = sig * np.sqrt(p)
  lo, hi = st["z_range"]
  conv = audit.convexity(C, k)
  r["conv_n"] = int((conv[::2] > TOL).sum())
  r["conv_mid_n"] = int((conv[1::2] > TOL).sum())
  r["cal_n"] = int((C[:-2:2] - C[2::2] > TOL).sum())
  e = np.abs(prep.T[:, None] - p[None, :]).argmin(axis=0)
  r["conv_runs"], r["cal_runs"] = runs_of(prep, e, m.points, lo, hi, k, C)
  wings = []
  for j, T in enumerate(p):
    for side, ze in (("put", lo), ("call", hi)):
      kk = scale[j] * np.array([ze, ze + np.sign(ze)])
      v, v1 = T * f.iv(T, kk) ** 2 / scale[j] ** 2
      ok, _, g0, _ = wing(scale[j], ze, v, v1 - v)
      fail = wing_fail(scale[j], ze, v, v1 - v)
      wings.append(dict(j=j, side=side, ok=bool(ok), fail=fail, g0=float(g0)))
  r["wings"] = wings
  if weights is not None:
    r["cert"] = certificate(knots, sl, weights)
    r["points"] = at_points(knots, sl, weights, m.points)
  return r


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
  """Per slice, the smallest g at CVI's butterfly strikes (points evenly
  strictly inside the knots) and at n points of the knot range; per pair
  of consecutive expiries, the largest excess w_i - w_i+1 of total
  variance at CVI's calendar strikes (points evenly on the knots, in the
  shorter expiry's z) and at n points of that range."""
  _, a, _, w = shapes(knots, sl, weights)
  zb = np.linspace(knots[0], knots[-1], points + 2)[1:-1]
  zc = np.linspace(knots[0], knots[-1], points)
  zd = np.linspace(knots[0], knots[-1], n)
  out: dict[str, list] = {c: [] for c in ("g_points", "g_dense")}
  out.update(cal_points=[], cal_dense=[])
  for i in range(len(sl)):
    for c, z in (("g_points", zb), ("g_dense", zd)):
      out[c].append(float(gj(a[i] * z, *w(i, a[i] * z)).min()))
    if i + 1 < len(sl):
      for c, z in (("cal_points", zc), ("cal_dense", zd)):
        d = w(i, a[i] * z)[0] - w(i + 1, a[i] * z)[0]
        out[c].append(float(d.max()))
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


def quote(prep, e, k):
  """Half-spread and tick (premium units) of the quote of expiry e
  nearest to k."""
  t = prep.t[prep.t.e.to_numpy() == e]
  q = t.iloc[int(np.abs(t.k.to_numpy() - k).argmin())]
  return float((q.ask - q.bid) / 2), float(q.tick)


def runs_of(prep, e, points, lo, hi, k, C):
  """Runs of convexity violations at the expiries and of calendar
  violations between consecutive expiries, sized at their worst point
  (module docstring). e maps pillars to the prepared expiries; [lo, hi]
  are the knots in z."""
  scale = prep.sigma_star[e] * np.sqrt(prep.T[e])
  prem, x = prep.scale[e], np.exp(k)
  conv = audit.convexity(C[::2], k)
  zb = np.linspace(lo, hi, points + 2)[1:-1][[0, -1]]
  out = []
  for j in range(len(conv)):
    for _, _, q in runs(conv[j]):
      z = k[q + 1] / scale[j]  # the middle strike of the worst butterfly
      dx = (x[q + 2] - x[q]) / 2
      half, tick = quote(prep, e[j], k[q + 1])
      out.append(
        dict(
          z=float(z),
          edge=bool(z < zb[0] or z > zb[1]),
          bf=float(conv[j, q] * dx * prem[j]),
          dK=float(prep.F[e[j]] * dx),
          half=half,
          tick=tick,
        )
      )
  D = C[:-2:2] - C[2::2]  # shorter minus longer expiry, at fixed K/F
  cal = []
  for j in range(len(D)):
    for _, _, q in runs(D[j]):
      (half, tick), (half2, _) = (quote(prep, e[i], k[q]) for i in (j, j + 1))
      price = float(D[j, q] * prem[j])
      cal.append(dict(price=price, half=half, half_next=half2, tick=tick))
  return out, cal


def certificate(knots, sl, weights):
  """The exact certificate on CVI's slices as fitted (smileforge.certify,
  as CVI+layer's cvi_check): the failed check ("" if they certify), its
  kind, slice and witness k, and the size of the failure in floating point
  at the witness, negative: w for positivity, g for butterfly, the
  total-variance gap w_i - w_i-1 for calendar, the outward slope of that
  gap beyond the end knots for tail order, and for a wing the smallest of
  w, the outward slope dw/dk, 2 less it, and g along the wing."""
  from smileforge import Rejected, certify

  fam, a, th, w = shapes(knots, sl, weights)
  try:
    certify(fam, np.c_[a, th])
    return dict(check="")
  except Rejected as exc:
    r: dict[str, Any] = dict(check=exc.check, kind=type(exc).__name__)
    r.update(slice=exc.slice, k=exc.k, size=None)
    if exc.slice is None or exc.k is None:
      return r
    i, kw, c = exc.slice, exc.k, exc.check
  if c in ("positivity", "butterfly"):
    W, W1, W2 = w(i, kw)
    r["size"] = float(W if c == "positivity" else gj(kw, W, W1, W2))
  elif c == "calendar" and np.isfinite(kw):
    r["size"] = float(w(i, kw)[0] - w(i - 1, kw)[0])
  elif c == "tail order":
    sgn = np.sign(kw)
    k0 = sgn * max(a[i - 1], a[i]) * abs(knots[-1 if sgn > 0 else 0])
    r["size"] = float(sgn * (w(i, k0)[1] - w(i - 1, k0)[1]))
  elif c == "wing":
    W, W1, _ = w(i, kw)
    s = np.sign(kw) * W1
    g = wing(a[i], kw / a[i], W / a[i] ** 2, s / a[i])[3]
    r["size"] = float(min(W, s, 2 - s, g))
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
      print(r["key"], r.get("flagged"), r["iterations"], flush=True)
  dest.write_text(json.dumps(out, default=float))
  return dest


def summary(path):
  """The facts of one stored diagnosis (prices in premium units: SPX index
  points, coin or forward units otherwise; ticks and half-spreads of the
  nearest quote of the shorter expiry):
  - surfaces, failed fits, surfaces the audit flags, with a convexity
    violation at an expiry (conv_surfaces) and a calendar inversion between
    expiries (cal_surfaces);
  - the worst butterfly: premium (conv_bf_worst) on grid strikes dK apart
    (conv_dK), in ticks and over the half-spread; runs, and runs in the
    last segment before an end knot (conv_runs_edge_segment);
  - the worst calendar inversion and the median over surfaces of each
    one's worst: price, ticks, over the half-spread;
  - runs that exceed the cost of trading their legs: four half-spreads
    for a butterfly, the two expiries' half-spreads for a calendar;
  - the largest excess of total variance at CVI's calendar strikes and on
    the dense scan; slices with g < 0 at CVI's butterfly strikes and on
    the dense scan;
  - wings failing the wing lemma, by first failed condition, and their
    smallest g at the end knot;
  - surfaces the certificate rejects; those of them the audit does not
    flag, at the solver's tolerance (|size| < SOLVER_TOL) or not (narrower
    than the audit's spacing, or outside its range)."""
  res = json.loads(Path(path).read_text())
  ok = [r for r in res if r["ok"]]
  out: dict[str, Any] = dict(surfaces=len(res), failed=len(res) - len(ok))
  out["flagged"] = sum(r["flagged"] for r in ok)
  out["conv_surfaces"] = sum(r["conv_n"] > 0 for r in ok)
  out["cal_surfaces"] = sum(r["cal_n"] > 0 for r in ok)

  def frame(c, cols):
    rows = [dict(q, key=r["key"]) for r in ok for q in r[c]]
    return pd.DataFrame(rows, columns=["key", *cols.split()])

  E = frame("conv_runs", "z edge bf dK half tick")
  K = frame("cal_runs", "price half half_next tick")
  E["ticks"], K["ticks"] = E.bf / E.tick, K.price / K.tick
  E["over_half"], K["over_half"] = E.bf / E.half, K.price / K.half
  if len(E):
    b = E.loc[E.bf.idxmax()]
    out.update(conv_bf_worst=b.bf, conv_dK=b.dK, conv_ticks_worst=b.ticks)
    out["conv_over_half_worst"] = b.over_half
  if len(K):
    w = K.loc[K.groupby("key").price.idxmax()]  # each surface's worst
    b = w.loc[w.price.idxmax()]
    for c in ("price", "ticks", "over_half"):
      out[f"cal_{c}_worst"] = b[c]
      out[f"cal_{c}_median_surface_worst"] = w[c].median()
  out["conv_runs"] = len(E)
  out["conv_runs_edge_segment"] = int(E.edge.sum()) if len(E) else 0
  out["conv_runs_over_cost"] = int((E.bf > 4 * E.half).sum())
  out["cal_runs_over_cost"] = int((K.price > K.half + K.half_next).sum())
  P = [r["points"] for r in ok if "points" in r]
  if P:
    flat = {c: np.concatenate([q[c] for q in P]) for c in P[0]}
    out["cal_points_max_w"] = flat["cal_points"].max(initial=-np.inf)
    out["cal_dense_max_w"] = flat["cal_dense"].max(initial=-np.inf)
    out["slices"] = len(flat["g_points"])
    out["slices_g_points_neg"] = int((flat["g_points"] < 0).sum())
    out["slices_g_dense_neg"] = int((flat["g_dense"] < 0).sum())
  W = pd.DataFrame([q for r in ok for q in r["wings"]])
  bad = W[~W.ok]
  out.update(wings=len(W), wings_fail=len(bad))
  out.update({f"wings_fail_{c}": int((bad.fail == c).sum()) for c in LEMMA})
  out["wings_fail_g0_min"] = bad.g0.min() if len(bad) else None
  cert = [(r["cert"], r["flagged"]) for r in ok if "cert" in r]
  if cert:
    rej = [(c, f) for c, f in cert if c["check"]]
    quiet = [c for c, f in rej if not f]
    tol = sum(
      c["size"] is not None and abs(c["size"]) < SOLVER_TOL for c in quiet
    )
    out.update(cert_rejected=len(rej), cert_rejected_not_flagged=len(quiet))
    out["cert_not_flagged_narrow_or_outside"] = len(quiet) - tol
    out["cert_not_flagged_tolerance"] = tol
  return out


def table(results):
  """The facts (`summary`) of every stored diagnosis in the current
  format, one column per file (data set and model)."""
  d = Path(results) / "cvi-diagnosis"
  cols = {}
  for p in sorted(d.glob("*.json")):
    res = json.loads(p.read_text())
    if all("conv_runs" in r for r in res if r["ok"]):
      cols[p.stem] = summary(p)
  return pd.DataFrame(cols)
