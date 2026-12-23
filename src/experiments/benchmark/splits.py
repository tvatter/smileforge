"""Held-out designs over target groups. Each split is (name, fold, test mask).

Groups are (expiry, strike) targets, so a call and a put at one strike and
maturity always fall on the same side. All designs depend only on strike and
expiry order, never on quotes, so the test set cannot leak into its own
definition.
"""

import numpy as np


def strike_blocks(groups, folds=5, block=4):
  """Contiguous blocks of `block` strikes per expiry, assigned round robin."""
  fold = np.empty(len(groups), int)
  for _, g in groups.groupby("e"):
    order = g.sort_values("strike").index.to_numpy()
    fold[order] = (np.arange(len(order)) // block) % folds
  return [("strike_block", f, fold == f) for f in range(folds)]


def wings(groups, share=0.25, minimum=2):
  """The outermost share of targets on each side of spot, per expiry."""
  put, call = np.zeros(len(groups), bool), np.zeros(len(groups), bool)
  for _, g in groups.groupby("e"):
    for side, mask in (("P", put), ("C", call)):
      s = g[g.side == side].sort_values("strike")
      n = int(np.floor(share * len(s)))
      if n < minimum or len(s) - n < minimum:
        continue
      idx = s.index.to_numpy()
      mask[idx[:n] if side == "P" else idx[-n:]] = True
  return [("wing", 0, put), ("wing", 1, call)]


def interior_expiries(groups, expiries, folds=5, block=1):
  """Blocks of `block` consecutive interior expiries, assigned round robin.

  The first and last expiries with targets are never held out: the surface
  does not extrapolate in time. Folds left empty (few interior expiries)
  are dropped."""
  inner = np.unique(groups.e)[1:-1]
  fold = (np.arange(len(inner)) // block) % folds
  e = groups.e.to_numpy()
  return [
    ("expiry", f, np.isin(e, inner[fold == f]))
    for f in range(folds)
    if (fold == f).any()
  ]


def all_splits(groups, expiries):
  return (
    strike_blocks(groups) + wings(groups) + interior_expiries(groups, expiries)
  )
