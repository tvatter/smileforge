"""Clocks and laws of time at the money: the numbers for a separate note.

Total variance at the money linear in time or a power of time, in calendar days
or in trading days. The standard monthly contracts settle at the open, so the
weight of their last day is a choice: 0.6 as on December 28, 0.5, 0 or 1. The
rule of White with the power of time is the published one between two expiries.
Smiles by CVI, S&P 500.

Usage, from the root of the repository at d47f142, with SMILEFORGE_DATA set and
src on PYTHONPATH:
  python review/papers/checks/clocks.py run FOLDER [FIRST LAST]
  python review/papers/checks/clocks.py report FOLDER
"""

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from paired import beyond_two_weeks, change, daily

import experiments.benchmark.rules_run as evaluation
from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.prep import CLOSED, Holidays

SET = "spx-test"  # July to December 2025
CHAINS = ("cycle-1", "cycle-2", "cycle-3", "monthlies", "thin-0.4", "thin-0.8")
RULES = ("strike", "rays", "white")
LAST_DAY = {"0.6": 0.6, "0.5": 0.5, "0": 0.0, "1": 1.0}
CLOCKS = ("calendar", *LAST_DAY)
CLOCK = {}  # calendar time of an expiry -> its trading times, for one market


def trading_times(market):
  """Trading days to each expiry, over 252, for each weight of the last day."""
  zone = "America/New_York"
  local = market.snapshot.tz_convert(zone).tz_localize(None)
  expiry = market.expiries.expiry_utc.dt.tz_convert(zone).dt.tz_localize(None)
  closed = Holidays().holidays(local.normalize(), expiry.max())
  closed = closed.append(pd.DatetimeIndex([CLOSED]))
  days = np.busday_count(
    np.datetime64(local.normalize(), "D"),
    expiry.to_numpy().astype("datetime64[D]"),
    holidays=closed.to_numpy().astype("datetime64[D]"),
  )
  at_open = (expiry.dt.hour < 12).to_numpy()
  return {c: (days - (1 - w) * at_open) / 252 for c, w in LAST_DAY.items()}


chains = evaluation.chains


def chains_with_clock(market):
  out = chains(market)
  times = trading_times(market)
  CLOCK.clear()
  for i, T in enumerate(out[0].T):
    CLOCK[float(T)] = {c: float(times[c][i]) for c in LAST_DAY}
  return out


def score_expiry(prep, e, lo, hi, times, rules=None):
  quotes = prep.t
  rows = np.flatnonzero((quotes.e == e) & np.isfinite(quotes.mid_iv))
  k = quotes.k.to_numpy()[rows]
  w0, w1, T = lo.atm**2, hi.atm**2, prep.T[e]
  cases = []  # two smiles with their times, the weight, the level at the money
  for c in CLOCKS:
    at = [z if c == "calendar" else CLOCK[float(z)][c] for z in (*times, T)]
    early, late = copy.copy(lo), copy.copy(hi)
    early.time, late.time = at[:2]
    weight, linear, power = 1.0, w1, w1
    if 0 < at[0] < at[1]:
      now = min(max(at[2], at[0]), at[1])
      weight = (now - at[0]) / (at[1] - at[0])
      linear, power = evaluation.level_between(w0, w1, at[:2], now)
    cases += [(early, late, weight, w) for w in (linear, power)]
  observed = min(max(prep.sigma_star[e] ** 2 * T, w0), w1)
  weight = (T - times[0]) / (times[1] - times[0])
  cases.append((lo, hi, weight, observed))

  def price(rule, case):
    try:
      return evaluation.RULES[rule](*case, k)
    except ArithmeticError:
      return np.full(k.shape, np.nan)

  prices = np.array([[price(r, case) for r in rules] for case in cases])
  return evaluation.totals(prep, e, rows, rules, prices)


def one_day(key):
  rows = evaluation.score(
    load(key), key, rules=list(RULES), fits=["cvi"], designs=list(CHAINS)
  )[0]
  return pd.DataFrame(rows)


evaluation.LEVELS = (
  *(f"{c} {law}" for c in CLOCKS for law in ("linear", "power")),
  "observed",
)
evaluation.chains = chains_with_clock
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


def report(folder):
  rows = beyond_two_weeks(folder)
  print(f"{rows.day.nunique()} days, errors in half-spreads")
  for chain, part in rows.groupby("chain"):
    series = {
      (rule, level): daily(part[part.rule == rule], level)
      for rule in RULES
      for level in evaluation.LEVELS
    }
    table = pd.DataFrame(
      {r: {w: series[r, w].mean() for w in evaluation.LEVELS} for r in RULES}
    )
    print(f"\n{chain}\n{table.round(3).to_string()}")
    for c in CLOCKS:
      usual = series["strike", f"{c} linear"]
      rays, white = (series[r, f"{c} power"] for r in ("rays", "white"))
      print(
        f"  clock {c:8s} rays, power of time: {change(rays, usual)}"
        f"  White as published: {change(white, usual)}"
      )


if __name__ == "__main__":
  command, folder, *days = sys.argv[1:]
  if command == "run":
    run(Path(folder), *map(int, days))
  else:
    report(Path(folder))
