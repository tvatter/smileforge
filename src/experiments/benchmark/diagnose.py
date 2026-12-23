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
- whether the solver's linearization passes converged.

`diagnose` writes one JSON record per snapshot to
$SMILEFORGE_DATA/results/cvi-diagnosis/DATASET.json; `summary` turns them
into one row per data set (cvi_diagnosis.csv in the report directory).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
  from .models import build_models
  from .prep import prepare
  from .run import pillar_sigma

  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  (m,) = build_models(model)
  if max_iter is not None:
    m.max_iter = max_iter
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
