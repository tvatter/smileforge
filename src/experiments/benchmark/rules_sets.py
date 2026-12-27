"""Paired tests between more than two rules, on their errors by day.

`confidence_set` is the model confidence set of Hansen, Lunde and Nason (2011,
Econometrica 79(2), 453-497) with their statistic T_max. `pooled` compares two
rules over several chains together. Both resample whole weeks, like the
intervals of rules_report.py, and with the same draws: the errors of
neighboring days depend on each other, and the rules have no parameter that is
fitted on the days that score them. Point 17 of docs/paper/protocol.md has the
reasons and the results.

A rule outside the set has a larger mean error than the others, beyond chance.
A rule inside it can still be worse: the days may be too few to show it.
"""

import numpy as np
import pandas as pd

from .rules_report import BOOT, SEED, blocks

LEVEL = 0.95


def means(errors, weeks, n=BOOT, seed=SEED):
  """The means of the columns of `errors` over its rows, and those of n
  resamples of whole weeks, one row each. A resample without a row is nan."""
  weeks = np.unique(weeks, return_inverse=True)[1]
  x = np.column_stack([errors, np.ones(len(errors))])
  m = weeks.max() + 1
  sums = np.array([np.bincount(weeks, c, m) for c in x.T])
  draw = np.random.default_rng(seed).integers(0, m, (n, m))
  total = np.array([s[draw].sum(axis=1) for s in sums])
  with np.errstate(divide="ignore", invalid="ignore"):
    return x[:, :-1].mean(axis=0), (total[:-1] / total[-1]).T


def confidence_set(errors, block=1, n=BOOT, seed=SEED):
  """The p-value of each rule. `errors` has a row for each day YYYYMMDD and a
  column for each rule, and only the days on which all of them have an error
  count. The set at the level c holds the rules with a p-value of at least
  1 - c. `block` is the number of weeks that are drawn together.

  The rule with the largest mean, relative to its standard error, leaves first.
  Its p-value is that of the test that all rules still in the set have the same
  mean, or the largest one before it. The last rule has the p-value 1."""
  errors = errors.dropna()
  mean, resampled = means(
    errors.to_numpy(), blocks(errors.index, block), n, seed
  )
  left, p, worst = [*range(len(mean))], {}, 0.0
  while len(left) > 1:
    d = mean[left] - mean[left].mean()
    noise = resampled[:, left]
    noise = noise - noise.mean(axis=1, keepdims=True) - d
    size = np.sqrt((noise**2).mean(axis=0))
    size = np.where(size > 0, size, np.inf)  # rules with one error every day
    t = d / size
    worst = max(worst, ((noise / size).max(axis=1) >= t.max()).mean())
    p[left.pop(int(t.argmax()))] = worst
  p[left[0]] = 1.0
  return pd.Series({r: p[i] for i, r in enumerate(errors.columns)})


def members(errors, block=1, level=LEVEL):
  """The rules in the confidence set at `level`."""
  p = confidence_set(errors, block)
  return [*p.index[p >= 1 - level]]


def pooled(chains, rule, base, n=BOOT, seed=SEED):
  """The change of the error from `base` to `rule` over several chains: the
  geometric mean of the ratios of their mean errors, minus 1, with its 95%
  percentile interval. `chains` is a list of tables like that of
  `confidence_set`. The calendar weeks are drawn for all of them together,
  since the chains share days and markets."""
  chains = [c[[rule, base]].dropna() for c in chains]
  weeks = blocks(np.concatenate([c.index for c in chains]))
  m = weeks.max() + 1
  draw = np.random.default_rng(seed).integers(0, m, (n, m))
  log, resampled, start = 0.0, 0.0, 0
  for c in chains:
    w = weeks[start : start + len(c)]
    start += len(c)
    a, b = (np.bincount(w, c[r], m) for r in (rule, base))
    log += np.log(a.sum() / b.sum()) / len(chains)
    ratio = a[draw].sum(axis=1) / b[draw].sum(axis=1)
    resampled += np.log(ratio) / len(chains)
  low, high = np.expm1(np.percentile(resampled, [2.5, 97.5]))
  return dict(change=np.expm1(log), change_lo95=low, change_hi95=high)
