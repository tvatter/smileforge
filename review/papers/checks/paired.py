"""Paired changes with 95% intervals from blocks of four weeks, as in the paper.

Used by atm_error.py and clocks.py.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)


def daily(rows, level):
  """The mean error of a day: over its hidden quotes, then over its designs."""
  sums = rows.groupby(["design", "day"])[[level, "n"]].sum()
  return (sums[level] / sums.n).groupby("day").mean()


def change(ours, theirs, draws=10_000):
  """Change in percent from one daily series to another, with its interval."""
  days = pd.concat([ours, theirs], axis=1).dropna()
  dates = pd.to_datetime(days.index.astype(str))
  blocks = np.unique((dates - dates.min()).days // 28, return_inverse=True)[1]
  sums = np.array([np.bincount(blocks, days.iloc[:, i]) for i in (0, 1)])
  number = sums.shape[1]
  picks = RNG.integers(0, number, (draws, number))
  a, b = sums[:, picks].sum(axis=2)
  low, high = 100 * (np.percentile(a / b, [2.5, 97.5]) - 1)
  value = 100 * (days.iloc[:, 0].sum() / days.iloc[:, 1].sum() - 1)
  return f"{value:+.0f}% [{low:+.0f}, {high:+.0f}]"


def beyond_two_weeks(folder):
  """All rows of a run, with the three cycles under one name."""
  files = sorted(folder.glob("*.parquet"))
  rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
  rows = rows[rows["T"] > 14 / 365].copy()
  rows["chain"] = rows.design.str.replace(r"^cycle-\d$", "cycle", regex=True)
  return rows
