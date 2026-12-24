"""Tables of the sweeps: python -m experiments.why.analyze DIR [--out DIR]

One table per data set and group of arms (one row per arm), the factorial's
marginal means, repairs of the LSCW fit side by side, the reach of the
damped repair, and the held-out errors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .arms import FACTORS

REGIONS = ("quoted", "knots", "wing")


def read(paths):
  out = []
  for p in paths:
    out += [json.loads(l) for l in Path(p).read_text().splitlines()]
  return pd.DataFrame(out)


def arms_table(d):
  """One row per arm, over snapshots, for the fit's own repair."""
  order = list(dict.fromkeys(d.arm))
  if "error" in d:
    d = d[d.error.isna()]
  u = d[d.repair == "undamped"].groupby("arm").ok.mean()
  d = d[d.repair.isin(["own", "long"])]
  g = d.groupby("arm")
  pairs = d.slices - 1
  t = {"n": g.size(), "certified_as_fitted": (d.cert0 == "").groupby(d.arm)}
  t["certified_as_fitted"] = t["certified_as_fitted"].mean()
  t["repaired"] = g.ok.mean()
  t["works"] = (d.ok & (d.move_p95 < 1)).groupby(d.arm).mean()
  t["repaired_undamped"] = u
  t["repaired_long"] = g.ok_any.mean()
  t["steps"] = g.repair_steps.median()
  t["damping"] = g.damp.median()
  # Moves of the repairs that succeed.
  ok = d[d.ok.astype(bool)]
  for c in ("move_mean", "move_p95", "move_max", "end_put_max"):
    t[c] = ok.groupby("arm")[c].median()
  t["end_call_max"] = ok.groupby("arm").end_call_max.median()
  t["param_move"] = ok.groupby("arm").param_move.median()
  if "blend" in d:
    t["gaps_on_blend"] = ok.groupby("arm").blend.sum() / (
      ok.groupby("arm").gaps.sum()
    )
  for c in REGIONS:
    t[f"g_{c}"] = (d[f"g_{c}"] / d.slices).groupby(d.arm).mean()
  for c in REGIONS:
    t[f"cal_{c}"] = (d[f"cal_{c}"] / pairs).groupby(d.arm).mean()
  for c in ("butterfly", "butterfly_quoted", "calendar", "calendar_quoted"):
    t[c] = g[c].median()
  t["negative_variance"] = (d.nonpositive > 0).groupby(d.arm).mean()
  t["max_param"] = g.max_param.median()
  if "rough_sd" in d:
    t["rough_sd"] = g.rough_sd.median()
  t["repair_ms"] = g.repair_ms.median()
  t["dist_fit"], t["dist_repaired"] = g.dist0.median(), g.dist1.median()
  return pd.DataFrame(t).loc[[a for a in order if a in g.groups]]


def factorial_table(d):
  """Mean success by level of each factor, and by pairs of factors."""
  d = d[(d.repair == "own") & d.arm.str.fullmatch(r"F[01]{5}")].copy()
  names = list(FACTORS)
  for i, c in enumerate(names):
    d[c] = d.arm.str[i + 1].astype(int)
  d["works"] = d.ok.astype(bool) & (d.move_p95 < 1)
  rows = []
  for i, c in enumerate(names):
    v = d.groupby(c).works.mean()
    rows.append(dict(factor=c, without=v[0], added=v[1]))
    for e in names[i + 1 :]:
      v = d.groupby([c, e]).works.mean()
      rows.append(
        dict(
          factor=f"{c} x {e}",
          without=v[0, 0],
          first=v[1, 0],
          second=v[0, 1],
          added=v[1, 1],
        )
      )
  return pd.DataFrame(rows)


def repairs_table(d, arm="lscw"):
  d = d[d.arm == arm]
  g = d.groupby("repair", sort=False)
  t = dict(n=g.size(), repaired=g.ok.mean(), steps=g.repair_steps.mean())
  for c in ("move_mean", "move_p95", "move_max", "end_call_max", "level_move"):
    t[c] = g[c].median()
  t["cost_per_quote"] = g.cost.median()
  t["dist_repaired"] = g.dist1.mean()
  t["gaps_on_blend"] = g.blend.sum() / g.gaps.sum()
  return pd.DataFrame(t)


def reach_table(d):
  """Success of the damped repair by how far the undamped one moves the
  shape parameters, over all arms that both can be compared on."""
  key = ["key", "arm"]
  own = d[d.repair == "own"].set_index(key).ok.astype(bool)
  u = d[(d.repair == "undamped") & (d.ok == True)].set_index(key)  # noqa: E712
  q = u[["param_move"]].join(own.rename("damped"), how="inner")
  q["bin"] = pd.cut(q.param_move, [-1, 0.7, 2, 4, 7, 10, 20, np.inf])
  return q.groupby("bin", observed=False).damped.agg(["size", "mean"])


def held_table(d):
  """Held-out errors by design: per-snapshot mean distance outside the
  spread, averaged over snapshots; on synthetic markets the IV RMSE in bp."""
  order = list(dict.fromkeys(d.arm))
  out = {}
  sse = "sse_fit" in d
  for st in ("fit", "final"):
    n = f"npred_{st}"
    if n not in d:
      continue
    q = d[d[n] > 0].copy()
    q["x"] = q[f"sse_{st}"] if sse else q[f"dist_{st}"] * q[n]
    if sse:
      g = q.groupby(["arm", "split"])[["x", n]].sum()
      v = 1e4 * np.sqrt(g.x / g[n])
    else:
      g = q.groupby(["arm", "split", "key"])[["x", n]].sum()
      v = (g.x / g[n]).groupby(["arm", "split"]).mean()
    for s, w in v.unstack().items():
      out[f"{s}_{st}"] = w
  out["repaired"] = d.groupby("arm").ok.mean()
  return pd.DataFrame(out).reindex(order)


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("dir")
  ap.add_argument("--out")
  a = ap.parse_args(argv)
  src = Path(a.dir)
  dest = Path(a.out or src / "tables")
  dest.mkdir(parents=True, exist_ok=True)
  pd.set_option("display.width", 250, "display.max_columns", 60)
  pd.set_option("display.max_rows", 500)
  sets = {}
  for ds in ("btc-dev", "synthetic", "spx-dev"):
    paths = [src / f"{g}-{ds}.jsonl" for g in ("all", "removals", "plain")]
    paths = [p for p in paths if p.exists() and p.stat().st_size]
    if paths:
      sets[ds] = read(paths)
  tables = {}
  for ds, d in sets.items():
    if "error" in d:
      print(ds, "errors", d[d.error.notna()].groupby("arm").size().to_dict())
      d = d[d.error.isna()]
    tables[f"arms-{ds}"] = arms_table(d)
    if d.arm.str.fullmatch(r"F[01]{5}").any():
      tables[f"factorial-{ds}"] = factorial_table(d)
    tables[f"repairs-{ds}"] = repairs_table(d)
    tables[f"reach-{ds}"] = reach_table(d)
  for p in sorted(src.glob("main-*.jsonl")) + sorted(src.glob("long-*.jsonl")):
    if p.stat().st_size:
      tables[p.stem] = arms_table(read([p]))
  for p in sorted(src.glob("heldout-*.jsonl")):
    if p.stat().st_size:
      tables[p.stem] = held_table(read([p]))
  for name, t in tables.items():
    t.to_csv(dest / f"{name}.csv")
    print(f"\n## {name}\n{t.round(4).to_string()}")


if __name__ == "__main__":
  main()
