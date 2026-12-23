"""Where the external audit flags CVI and LSCW as fitted, how large the
violations are, and what the exact certificate and the note's wing lemma
(lem:wing) say about their slices.

A model (MODELS: CVI, CVI-fine, or LSCW-fit, the raw slices of
smileforge's fit before any repair, the `fit` stage of stages.py) is fitted
to all the quotes of each snapshot, as in `run`, and audited on the same
grid (audit.py). None of these surfaces is certified, and none becomes a
smileforge.Surface. For each fit, `surface` records:

- the audit's counts. Where a slice's total variance is not positive at a
  strike of the audit's grid, there is no call to audit: such a surface
  counts as flagged, a nonpositive variance being a violation, and is
  sized at the expiries on the strikes where the variance is positive;
- the butterflies at each expiry (`butterflies`). On three strikes
  K_l < K < K_r of the audit's grid, neighbors or not, the butterfly holds
  lam = (K_r - K) / (K_r - K_l) calls at K_l and 1 - lam at K_r, and is
  short one call at K; it is worth less than zero by the height of C(K)
  above the chord, at most C(K) less the lower convex envelope of the
  calls. One butterfly is kept per segment of the envelope that spans a
  strike where the audit finds negative mass: the one with the largest
  premium, with its two ends and middle strike;
- the calendar inversions between consecutive expiries (`inversions`): per
  run of consecutive strikes at fixed K/F, the largest excess of the
  shorter expiry's call over the longer one's;
- per slice, the smallest density factor g (Gatheral and Jacquier) on a
  dense scan of the knot range; per pair of consecutive expiries, the
  largest excess of the shorter expiry's total variance on a dense scan.
  For CVI, the same at the strikes where it constrains them (`at_points`);
- each wing beyond an end knot, where the shape is affine: the wing lemma's
  conditions in floating point (`wing`, `wing_fail`);
- the exact certificate (smileforge.certify) of the slices as fitted: the
  failed check and, in floating point at its witness, the size of the
  failure (`certificate`).

Sizes are premiums: index points on SPX, coin on BTC, fractions of the
forward on synthetic markets. The tick is that of the quote nearest in k to
the middle strike (for an inversion, the shorter expiry's). The cost of
trading a violation is one half-spread per option bought or sold, that of
the quote of the leg's expiry nearest in k to the leg's strike, times the
number of options in the leg: lam, 1 and 1 - lam for a butterfly; for an
inversion, one option of the shorter expiry and as many of the longer one
as have the same discounted forward. A ratio to the cost below 1 means that
crossing the spreads costs more than the violation is worth. The largest
ratio is searched over all strikes of the grid (`worst_ratio`), since the
butterfly with the largest premium need not have the largest ratio, and
again over the strikes between the lowest and the highest quote of the
expiry (of both, for an inversion): beyond them a leg cannot be traded, and
its cost is only that of the last quote.
Midpoints are not sized: a midpoint blends the calls of its two expiries at
fixed K/F with one weight, so its violations are fractions of theirs.

`diagnose` writes the records of a data set to
$SMILEFORGE_DATA/results/cvi-diagnosis/NAME.json; `table` turns every
stored file into one column of facts (cvi_diagnosis.csv; rows in
`summary`).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import audit, black

MODELS = ("CVI", "CVI-fine", "LSCW-fit")
CHECKS = ("bounds", "slope", "convexity", "calendar")
TOL = audit.TOL
# A failure smaller than this (in the check's own units: g, total variance,
# dw/dk) is at the solver's tolerance: Clarabel's defaults are 1e-8.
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


def fitted(prep, model):
  """A model of MODELS as fitted: its Fitted and, unless the fit failed,
  its slices as smileforge rows [a, theta...] of a family, with CVI's
  number of strikes per discretized constraint (None for LSCW)."""
  from smileforge import Clamped

  from .models import Smileforge, build_models
  from .stages import drafts

  if model == "LSCW-fit":
    f = Smileforge().fit(prep)
    raw, _ = drafts(f)["fit"]  # a Draft: evaluated, never a Surface
    return raw, f.status["surface"].family, f.status["trace"]["fitted"], None
  (m,) = build_models(model)
  knots, sl, weights, st = m.calibrate(prep)
  f = m.fitted(knots, sl, weights, st)
  if not f.ok:
    return f, None, None, m.points
  sig = np.array([s.sigma_star for s in sl])
  a = sig * np.sqrt([s.T for s in sl])
  th = np.array([weights[s.T] / s.sigma_star**2 for s in sl])
  return f, Clamped(knots), np.c_[a, th], m.points


def variance(fam, rows):
  """w(i, k): the total variance of slice i and its first two derivatives
  in k, in floating point."""

  def w(i, k):
    a, *th = rows[i]
    v, d1, d2 = fam.at(np.asarray(k, float) / a, second=True)
    return a**2 * (fam.constant + v @ th), a * d1 @ th, d2 @ th

  return w


def surface(key, model="CVI"):
  """Fit a model of MODELS to all the quotes of one snapshot and record its
  violations (module docstring)."""
  from .__main__ import load
  from .prep import prepare
  from .run import pillar_sigma

  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  f, fam, rows, points = fitted(prep, model)
  st = f.status
  r = dict(key=key, ok=bool(f.ok), converged=st.get("converged"))
  r["iterations"] = st.get("iterations")
  if not f.ok:
    return r
  w, a, p = variance(fam, rows), np.asarray(rows)[:, 0], f.pillars
  sig = pillar_sigma(prep, f)
  _, k = audit.grid(f, sig)
  W = np.array([w(i, k)[0] for i in range(len(p))])
  C = np.where(W > 0, black.call(k, np.maximum(W, 0)), np.nan)
  r["nonpositive"] = int((W <= 0).any(axis=1).sum())
  r["flagged"] = r["nonpositive"] > 0
  if not r["flagged"]:
    au = audit.audit(f, sig)
    r["flagged"] = bool(au["any"])
    r.update({f"{c}_n": au[c]["count"] for c in CHECKS})
    r.update({f"{c}_worst": au[c]["worst"] for c in CHECKS})
  r["conv_n"] = int((audit.convexity(C, k) > TOL).sum())
  r["cal_n"] = int((C[:-1] - C[1:] > TOL).sum())
  e = np.abs(prep.T[:, None] - p[None, :]).argmin(axis=0)
  Q = [quotes(prep, i, k) for i in e]
  # CVI's outermost butterfly strikes, in z = k / a.
  lo, hi = fam.knots[0], fam.knots[-1]
  zb = None if points is None else np.linspace(lo, hi, points + 2)[[1, -2]]
  r["butterflies"], r["inversions"] = [], []
  conv, convq, cal, calq = [0.0], [0.0], [0.0], [0.0]  # largest ratios
  for i in range(len(p)):
    prem, F = prep.scale[e[i]], prep.F[e[i]]
    half, tick, quoted = Q[i]
    y, s = C[i] * prem, quoted & np.isfinite(C[i])
    b = butterflies(k, y, half, tick, TOL * prem)
    if b:
      t = np.isfinite(y)
      conv.append(worst_ratio(np.exp(k[t]), y[t], half[t]))
      convq.append(worst_ratio(np.exp(k[s]), y[s], half[s]))
    for q in b:
      q["quoted"] = bool(quoted[np.searchsorted(k, q["k"][1])])
      z = q["k"][1] / a[i]
      q["edge"] = None if zb is None else bool(z < zb[0] or z > zb[1])
      q.update(T=p[i], K=[float(F * np.exp(x)) for x in q.pop("k")])
    r["butterflies"] += b
    if i + 1 < len(p):
      n = prem / prep.scale[e[i + 1]]  # options of the longer expiry
      D, cost = (C[i] - C[i + 1]) * prem, half + n * Q[i + 1][0]
      both = quoted & Q[i + 1][2]
      cal.append(np.nanmax(D / cost))
      calq.append(np.nanmax((D / cost)[both], initial=0.0))
      r["inversions"] += [
        dict(
          price=float(D[q]),
          ticks=float(D[q] / tick[q]),
          over_cost=float(D[q] / cost[q]),
          quoted=bool(both[q]),
          beyond=bool(not lo <= k[q] / a[i] <= hi),
        )
        for _, _, q in runs(D, TOL * prem)
      ]
  r["conv_over_cost"], r["cal_over_cost"] = float(max(conv)), float(max(cal))
  r["conv_over_cost_quoted"] = float(max(convq))
  r["cal_over_cost_quoted"] = float(max(calq))
  r["wings"] = []
  for i in range(len(p)):
    for side, ze in (("put", lo), ("call", hi)):
      W0, W1, _ = w(i, a[i] * ze)
      v, m = float(W0 / a[i] ** 2), float(np.sign(ze) * W1 / a[i])
      ok, s, g0, g = wing(a[i], ze, v, m)
      fail = wing_fail(a[i], ze, v, m)
      q = dict(j=i, side=side, ok=bool(ok), fail=fail, g0=float(g0))
      r["wings"].append(dict(q, size=float(min(v, s, 2 - s, g))))
  r["cert"] = certificate(fam, rows)
  r["points"] = at_points(fam, rows, points)
  return r


def gj(k, W, W1, W2):
  """Gatheral and Jacquier's density factor g; -inf where W <= 0."""
  with np.errstate(divide="ignore", invalid="ignore"):
    g = (1 - k * W1 / (2 * W)) ** 2 - W1**2 / 4 * (1 / W + 0.25) + W2 / 2
  return np.where(W > 0, g, -np.inf)


def at_points(fam, rows, points=None, n=4001):
  """Per slice, the smallest g at n points of the knot range (g_dense); per
  pair of consecutive expiries, the largest excess w_i - w_i+1 of total
  variance at n points of the shorter expiry's knot range (cal_dense). With
  points, also at CVI's butterfly strikes (g_points: evenly spaced strictly
  inside the knots) and calendar strikes (cal_points: evenly spaced on the
  knots, in the shorter expiry's z)."""
  w, lo, hi = variance(fam, rows), fam.knots[0], fam.knots[-1]
  zg, zc = {"g_dense": np.linspace(lo, hi, n)}, {}
  zc["cal_dense"] = zg["g_dense"]
  if points is not None:
    zg["g_points"] = np.linspace(lo, hi, points + 2)[1:-1]
    zc["cal_points"] = np.linspace(lo, hi, points)
  out: dict[str, list] = {c: [] for c in (*zg, *zc)}
  for i, (a, *_) in enumerate(rows):
    for c, z in zg.items():
      out[c].append(float(gj(a * z, *w(i, a * z)).min()))
    if i + 1 < len(rows):
      for c, z in zc.items():
        d = w(i, a * z)[0] - w(i + 1, a * z)[0]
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


def quotes(prep, e, k):
  """Half-spread and tick (premium units) of the quotes of expiry e nearest
  to each k, and whether k lies between its lowest and highest quote."""
  t = prep.t[prep.t.e.to_numpy() == e]
  near = np.abs(t.k.to_numpy()[:, None] - k).argmin(axis=0)
  half = (t.ask - t.bid).to_numpy(float) / 2
  quoted = (k >= t.k.min()) & (k <= t.k.max())
  return half[near], t.tick.to_numpy(float)[near], quoted


def envelope(x, y):
  """Indices of the vertices of the lower convex envelope of (x, y), x
  increasing."""
  v = []
  for q in range(len(x)):
    while len(v) > 1:
      l, m = v[-2:]
      if (y[m] - y[l]) * (x[q] - x[l]) < (y[q] - y[l]) * (x[m] - x[l]):
        break
      v.pop()  # m is on or above the chord from l to q
    v.append(q)
  return np.array(v)


def worst_ratio(x, y, h):
  """The largest ratio, over any three of the strikes x, of the premium of
  the butterfly on the calls y to its cost, h being the half-spread at each
  strike (module docstring); 0 without one. A butterfly has a ratio above
  rho if and only if y - rho h at its middle strike is above its chord of
  y + rho h: each step moves rho to the ratio of the butterfly furthest
  above, and none is left at the largest ratio (Dinkelbach's method)."""
  rho = 0.0
  while True:
    v = envelope(x, y + rho * h)
    d = y - rho * h - np.interp(x, x[v], (y + rho * h)[v])
    q = int(d.argmax())
    if d[q] <= 0:
      return rho
    l, r = v[v < q][-1], v[v > q][0]
    lam = (x[r] - x[q]) / (x[r] - x[l])
    gap = y[q] - lam * y[l] - (1 - lam) * y[r]
    new = float(gap / (lam * h[l] + h[q] + (1 - lam) * h[r]))
    if new <= rho:
      return rho
    rho = new


def butterflies(k, y, half, tick, tol):
  """The butterflies of one expiry (module docstring) from its calls y in
  premium at log-strikes k, NaN where they do not exist: per segment of
  their lower convex envelope that spans a strike with negative mass above
  tol, the log-strikes (k), premium (price), ticks and ratio to the cost of
  the one with the largest premium."""
  s = np.isfinite(y)
  k, x, y, half, tick = k[s], np.exp(k[s]), y[s], half[s], tick[s]
  bad = np.r_[False, audit.convexity(y[None], k)[0] > tol, False]
  out = []
  for l, r in pairwise(envelope(x, y)):
    if not bad[l + 1 : r].any():
      continue
    lam = (x[r] - x[l : r + 1]) / (x[r] - x[l])
    d = y[l : r + 1] - lam * y[l] - (1 - lam) * y[r]
    i = int(d.argmax())
    q = l + i
    cost = lam[i] * half[l] + half[q] + (1 - lam[i]) * half[r]
    b: dict[str, Any] = dict(k=[k[l], k[q], k[r]], price=float(d[i]))
    out.append(b | dict(ticks=d[i] / tick[q], over_cost=d[i] / cost))
  return out


def certificate(fam, rows):
  """The exact certificate on slices as fitted (smileforge.certify, for CVI
  as CVI+ops's cvi_check): the failed check ("" if they certify), its
  kind, slice and witness k, and the size of the failure in floating point
  at the witness, negative: w for positivity, g for butterfly, the
  total-variance gap w_i - w_i-1 for calendar, the outward slope of that
  gap beyond the end knots for tail order, and for a wing the smallest of
  w, the outward slope dw/dk, 2 less it, and g along the wing."""
  from smileforge import Rejected, certify

  w, a = variance(fam, rows), np.asarray(rows)[:, 0]
  try:
    certify(fam, rows)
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
    k0 = sgn * max(a[i - 1], a[i]) * abs(fam.knots[-1 if sgn > 0 else 0])
    r["size"] = float(sgn * (w(i, k0)[1] - w(i - 1, k0)[1]))
  elif c == "wing":
    W, W1, _ = w(i, kw)
    s = np.sign(kw) * W1
    g = wing(a[i], kw / a[i], W / a[i] ** 2, s / a[i])[3]
    r["size"] = float(min(W, s, 2 - s, g))
  return r


def _surface(args):
  return surface(*args)


def diagnose(dataset, workers=6, limit=None, model="CVI"):
  from .__main__ import ROOT, keys

  ks = keys(dataset)[:limit]
  name = dataset + ("" if model == "CVI" else f"-{model}")
  dest = ROOT / "results" / "cvi-diagnosis" / f"{name}.json"
  dest.parent.mkdir(parents=True, exist_ok=True)
  print(f"{len(ks)} snapshots -> {dest}", flush=True)
  jobs = [(q, model) for q in ks]
  out = []
  with ProcessPoolExecutor(workers) as ex:
    for r in ex.map(_surface, jobs):
      out.append(r)
      print(r["key"], r.get("flagged"), r["iterations"], flush=True)
  dest.write_text(json.dumps(out, default=float))
  return dest


def depth(r):
  """The largest failure of a record's slices, each in its own units: at
  the certificate's witness (its first failure, not its worst), on the
  dense scans and on the wings."""
  low = [r["cert"]["size"], *r["points"]["g_dense"]]
  low += [q["size"] for q in r["wings"]]
  return max(*(-v for v in low), *r["points"]["cal_dense"])


def summary(path):
  """The facts of one stored diagnosis; units, ticks and costs are those of
  the module docstring. SOLVER_TOL separates failures at the solver's
  tolerance from the others.
  - surfaces, failed (fits), flagged (by the audit, or for a nonpositive
    variance), nonpositive (surfaces with a total variance that is not
    positive on the audit's grid), conv_surfaces (with a butterfly
    violation at an expiry), cal_surfaces (with a calendar inversion
    between expiries);
  - conv_{price,ticks,over_cost}_worst: the butterfly with the largest
    premium, with its expiry (conv_days) and strikes (conv_K_*); and
    _median_surface_worst: the median, over the surfaces with one, of each
    one's worst. conv_over_cost_max: the largest ratio to the cost of any
    butterfly; conv_over_cost_surfaces: the surfaces where one is worth
    more than its cost; the same with _quoted: on strikes between the
    expiry's lowest and highest quote;
  - cal_*: the same for the inversions;
  - conv_butterflies, those whose middle strike lies beyond the expiry's
    quotes, and beyond CVI's outermost butterfly strikes; cal_runs, those
    whose worst strike lies beyond the quotes of one of the two expiries,
    and beyond the shorter one's end knots, where CVI constrains slopes
    only;
  - cal_points_max_w, cal_dense_max_w: the largest excess of the shorter
    expiry's total variance at CVI's calendar strikes and anywhere on the
    knots;
  - slices, and those with g < 0 (beyond tolerance) at CVI's butterfly
    strikes and anywhere on the knots;
  - wings, those failing the wing lemma, by first failed condition, and
    at tolerance; wings_g0_min, the smallest g at an end knot;
  - cert_rejected (surfaces), those not flagged, and among these the ones
    at the solver's tolerance (`depth`); the audit misses the others: they
    lie between its strikes or beyond them, or are below its tolerance.
  Rows on CVI's constrained strikes are empty for LSCW, which has none."""
  res = json.loads(Path(path).read_text())
  ok = [r for r in res if r["ok"]]
  cvi = any("g_points" in r["points"] for r in ok)
  out: dict[str, Any] = dict(surfaces=len(res), failed=len(res) - len(ok))
  out["flagged"] = sum(r["flagged"] for r in ok)
  out["nonpositive"] = sum(r["nonpositive"] > 0 for r in ok)
  out["conv_surfaces"] = sum(r["conv_n"] > 0 for r in ok)
  out["cal_surfaces"] = sum(r["cal_n"] > 0 for r in ok)

  def frame(c, cols):
    rows = [dict(q, key=r["key"]) for r in ok for q in r[c]]
    return pd.DataFrame(rows, columns=["key", *cols.split()])

  E = frame("butterflies", "price ticks over_cost quoted edge T K")
  K = frame("inversions", "price ticks over_cost quoted beyond")
  for c, x in (("conv", E), ("cal", K)):
    if len(x):
      w = x.loc[x.groupby("key").price.idxmax()]  # each surface's worst
      b = w.loc[w.price.idxmax()]
      for s in ("price", "ticks", "over_cost"):
        out[f"{c}_{s}_worst"] = b[s]
        out[f"{c}_{s}_median_surface_worst"] = w[s].median()
      if c == "conv":
        out["conv_days"] = 365 * b["T"]
        out.update(zip(("conv_K_low", "conv_K_mid", "conv_K_high"), b.K))
    for s in ("", "_quoted"):
      ratio = np.array([r[f"{c}_over_cost{s}"] for r in ok])
      out[f"{c}_over_cost{s}_max"] = ratio.max()
      out[f"{c}_over_cost{s}_surfaces"] = int((ratio > 1).sum())
  out["conv_butterflies"] = len(E)
  out["conv_butterflies_beyond_quotes"] = len(E) - int(E.quoted.sum())
  if cvi:
    out["conv_butterflies_edge_segment"] = int(E.edge.astype(bool).sum())
  out["cal_runs"] = len(K)
  out["cal_runs_beyond_quotes"] = len(K) - int(K.quoted.sum())
  out["cal_runs_beyond_knots"] = int(K.beyond.astype(bool).sum())
  P = [r["points"] for r in ok]
  flat = {c: np.concatenate([q[c] for q in P]) for c in P[0]}
  for c in ("cal_points", "cal_dense"):
    if c in flat:
      out[f"{c}_max_w"] = flat[c].max(initial=-np.inf)
  out["slices"] = len(flat["g_dense"])
  for c in ("g_points", "g_dense"):
    if c in flat:
      out[f"slices_{c}_neg"] = int((flat[c] < -SOLVER_TOL).sum())
  W = pd.DataFrame([q for r in ok for q in r["wings"]])
  bad = W[~W.ok]
  out.update(wings=len(W), wings_fail=len(bad))
  out.update({f"wings_fail_{c}": int((bad.fail == c).sum()) for c in LEMMA})
  out["wings_fail_tolerance"] = int((bad["size"] > -SOLVER_TOL).sum())
  out["wings_g0_min"] = W.g0.min()
  rej = [r for r in ok if r["cert"]["check"]]
  quiet = [r for r in rej if not r["flagged"]]
  tol = sum(depth(r) < SOLVER_TOL for r in quiet)
  out.update(cert_rejected=len(rej), cert_rejected_not_flagged=len(quiet))
  out["cert_not_flagged_missed"] = len(quiet) - tol
  out["cert_not_flagged_tolerance"] = tol
  return out


def table(results):
  """The facts (`summary`) of every stored diagnosis in the current
  format, one column per file (data set and model)."""
  d = Path(results) / "cvi-diagnosis"
  cols = {}
  for p in sorted(d.glob("*.json")):
    res = json.loads(p.read_text())
    if all("butterflies" in r for r in res if r["ok"]):
      cols[p.stem] = summary(p)
  rows = list(dict.fromkeys(c for x in cols.values() for c in x))
  return pd.DataFrame(cols, index=rows)
