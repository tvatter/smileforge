"""What the paper needs of the runs with raw SVI, in two small tables.

  PYTHONPATH=SRC python -B docs/paper/numbers/svi_report.py RUNS OUT DATA...

RUNS has the folders rules-DATA (`bench rules DATA --fits svi`) and smiles-DATA
(svi_smiles.py) of each data set. OUT gets

- days.parquet: the errors of each day beyond two weeks, by data set, chain and
  rule, exactly as make_numbers.py computes them for the other fits;
- smiles.csv, a row for each data set: the fits and those refused by the check;
  the pairs of neighboring smiles that crossed after the first step of the fit,
  the smiles that the second step changed, and by how much; the smiles that
  meet none of the paper's conditions; the pairs of neighboring smiles that fail
  that of the theorem on averages of V, where both have to meet the same one of
  its two on every ray (rules.conditions), with their largest V^2 - k V V' on
  the rays between the quotes, and the least density of the averages of all
  pairs; and the distance from the quotes on the chain that hides nothing, at
  expiries more than two weeks away.
"""

import argparse
from pathlib import Path

import pandas as pd
from make_numbers import by_day, load

from experiments.benchmark import rules_report as rr
from experiments.benchmark.rules_run import THIRD


def days(runs, ds):
  out = pd.concat(by_day(load(runs, ds, THIRD)[0]), names=["design", "day"])
  out = out.rename_axis(columns="rule").stack().rename("error")
  return out.reset_index().assign(data=ds)


def smiles(runs, ds):
  f = pd.read_parquet(runs / f"rules-{ds}" / "fits.parquet")
  f = f[(f.clock == rr.main_clock(f)) & (f.error != "two expiries at one time")]
  s = pd.read_parquet(runs / f"smiles-{ds}" / "smiles.parquet")
  q = pd.read_parquet(runs / f"smiles-{ds}" / "quotes.parquet")
  last = s.groupby(["snapshot", "design"]).e.transform("max") == s.e
  pairs, far = s[~last], q[q["T"] * 365 > rr.SHORT]
  out = dict(fits=len(f), refused=int((~f.ok).sum()))
  for name, part in (("all", s.design == "all"), ("few", s.design != "all")):
    p, x = pairs[part[~last]], s[part]
    out |= {f"pairs_{name}": len(p), f"crossed_{name}": p.crossed.mean()}
    out |= {f"smiles_{name}": len(x), f"moved_{name}": x.moved.mean()}
  out["without"] = int((~(s.volatility | s.variance)).sum())
  out |= {
    f"without_{c}": int((~s[c]).sum()) for c in ("volatility", "variance")
  }
  g = pd.read_parquet(
    runs / f"rules-{ds}" / "gaps.parquet",
    columns=["clock", "ok", "reach_quoted", "g_rays"],
  )
  g = g[g.clock == rr.main_clock(g)]
  out |= dict(gaps=len(g), gaps_fail=int((~g.ok).sum()))
  out |= dict(fail_quoted=g.reach_quoted[~g.ok].max(), density=g.g_rays.min())
  out |= {
    f"change{100 * p:g}": far.change.quantile(p) for p in (0.5, 0.95, 0.99)
  }
  out["off"] = far.off.median()
  out["inside"] = far.inside.mean()
  return pd.Series(out, name=ds)


def main():
  parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
  parser.add_argument("runs", type=lambda p: Path(p).expanduser())
  parser.add_argument("out", type=lambda p: Path(p).expanduser())
  parser.add_argument("data", nargs="+")
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  t = pd.concat([days(args.runs, ds) for ds in args.data], ignore_index=True)
  t.to_parquet(args.out / "days.parquet", index=False)
  s = pd.DataFrame([smiles(args.runs, ds) for ds in args.data])
  s.to_csv(args.out / "smiles.csv", index_label="data")
  print(s.T.to_string())


if __name__ == "__main__":
  main()
