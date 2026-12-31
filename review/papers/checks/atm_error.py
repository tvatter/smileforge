"""How wrong may the volatility at the money be? The figure of finding 1.

Equal strike (averages of V^2) and rays (averages of V) both get the volatility
at the money of the hidden expiry plus the same error. As in the paper it is
clipped to the range of its two neighbors. Smiles by CVI, S&P 500.

Usage, from the root of the repository at d47f142, with SMILEFORGE_DATA set and
src on PYTHONPATH:
  python review/papers/checks/atm_error.py run FOLDER [FIRST LAST]
  python review/papers/checks/atm_error.py report FOLDER
  python review/papers/checks/atm_error.py figure FOLDER FILE.pdf
SET can be any data set of the evaluation. The figure in ../figures is from
July to December 2025, and that of the paper would need the whole sample.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from paired import beyond_two_weeks, change, daily

import experiments.benchmark.rules_run as evaluation
from experiments.benchmark.__main__ import keys, load

SET = "spx-test"  # July to December 2025
CHAINS = ("cycle-1", "cycle-2", "cycle-3", "monthlies", "thin-0.4", "thin-0.8")
ERRORS = (-20, -10, -5, 0, 5, 10, 15, 20, 30)  # basis points
RULES = ("strike", "rays")


def column(error):
  return f"d{error:+d}"


def score_expiry(prep, e, lo, hi, times, rules=None):
  """Replaces the levels of the evaluation by the observed one plus errors."""
  quotes = prep.t
  rows = np.flatnonzero((quotes.e == e) & np.isfinite(quotes.mid_iv))
  k = quotes.k.to_numpy()[rows]
  w0, w1, T = lo.atm**2, hi.atm**2, prep.T[e]
  weight = (T - times[0]) / (times[1] - times[0])
  observed = prep.sigma_star[e]
  levels = [min(max((observed + 1e-4 * d) ** 2 * T, w0), w1) for d in ERRORS]

  def price(rule, level):
    try:
      return evaluation.RULES[rule](lo, hi, weight, level, k)
    except ArithmeticError:
      return np.full(k.shape, np.nan)

  prices = np.array([[price(r, w) for r in rules] for w in levels])
  usual = np.sqrt(((1 - weight) * w0 + weight * w1) / T)
  extra = dict(usual_error=1e4 * (usual - observed))
  totals = evaluation.totals(prep, e, rows, rules, prices)
  return [row | extra for row in totals]


def one_day(key):
  rows = evaluation.score(
    load(key), key, rules=list(RULES), fits=["cvi"], designs=list(CHAINS)
  )[0]
  return pd.DataFrame(rows)


evaluation.LEVELS = tuple(column(d) for d in ERRORS)
evaluation.score_expiry = score_expiry
for name in ("conditions", "violations", "densities"):  # not needed here
  setattr(evaluation, name, lambda *_: {})


def run(folder, first=0, last=None):
  folder.mkdir(parents=True, exist_ok=True)
  days = keys(SET)[first:last]
  with ProcessPoolExecutor(2) as pool:
    rows = pd.concat(pool.map(one_day, days), ignore_index=True)
  rows.to_parquet(folder / f"{first:03d}.parquet", index=False)
  print(f"{len(days)} days, {len(rows)} rows")


def figure(folder, file):
  """The four monthly expiries, in the look of the paper's figures."""
  import matplotlib.pyplot as plt

  from experiments.note_figure import FIT, TRUTH, style

  rows = beyond_two_weeks(folder)
  rows = rows[rows.chain == "cycle"]
  usual = rows.drop_duplicates(["snapshot", "design", "e"]).usual_error.mean()
  style()
  _, ax = plt.subplots(figsize=(4.6, 2.6), layout="constrained")
  names = {"strike": "$V^2$ at equal strike", "rays": "$V$ along rays"}
  for rule, color in (("strike", TRUTH), ("rays", FIT)):
    part = rows[rows.rule == rule]
    means = [daily(part, column(d)).mean() for d in ERRORS]
    ax.plot(ERRORS, means, "o-", color=color, ms=4, lw=1.6, label=names[rule])
  ax.axvline(usual, color="0.5", lw=0.8)
  ax.annotate(
    f"usual\ninterpolation\n{usual:+.0f} bp",
    (usual, 0.02),
    xycoords=("data", "axes fraction"),
    xytext=(4, 2),
    textcoords="offset points",
    fontsize=7,
    color="0.35",
  )
  ax.set_xlabel("error of the volatility at the money (basis points)")
  ax.set_ylabel("error of the prices (half-spreads)")
  ax.set_ylim(0)
  ax.legend(frameon=False, loc="upper center")
  plt.savefig(file, dpi=200)


def report(folder):
  rows = beyond_two_weeks(folder)
  print(f"{rows.day.nunique()} days, errors in half-spreads")
  hidden = rows.drop_duplicates(["snapshot", "design", "e"])
  for chain, part in rows.groupby("chain"):
    series = {
      (rule, d): daily(part[part.rule == rule], column(d))
      for rule in RULES
      for d in ERRORS
    }
    usual = hidden[hidden.chain == chain].usual_error
    print(f"\n{chain}, usual interpolation {usual.mean():+.1f} bp on average")
    print("  error  strike    rays  change")
    for d in ERRORS:
      strike, rays = series["strike", d], series["rays", d]
      print(
        f"  {d:+4d}  {strike.mean():7.3f} {rays.mean():7.3f}"
        f"  {change(rays, strike)}"
      )


if __name__ == "__main__":
  command, folder, *rest = sys.argv[1:]
  if command == "run":
    run(Path(folder), *map(int, rest))
  elif command == "figure":
    figure(Path(folder), rest[0])
  else:
    report(Path(folder))
