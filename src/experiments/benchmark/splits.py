"""Held-out designs over target groups. Each split is (name, fold, test mask).

Groups are (expiry, strike) targets, so a call and a put at one strike and
maturity always fall on the same side. All designs depend only on strikes and
expiry times, never on quotes, so the test set cannot leak into its own
definition. `between` holds out whole expiries to score the rules between
them (rules.py).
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


SPACINGS = (0.4, 0.8)
SOON = 2 / 365  # a monthly expiry closer than this is not in a `cycle`


def cycle(T, month, c):
  """The positions of the four monthly expiries that Cboe lists at a time for a
  stock of the quarterly cycle c (1 to 3, for January to March), or None if one
  of them is missing: the next two months, and the next two months of the cycle
  after them. The first month is that of the first monthly expiry at least SOON
  away. T: the increasing maturities. month: 12 x year + month (1 to 12) of
  each standard monthly expiry, and a negative number for the others."""
  at = {m: i for i, m in enumerate(month) if m >= 0 and T[i] >= SOON}
  if not at:
    return None
  first = min(at)
  later = (m for m in range(first + 2, first + 8) if m % 3 == c % 3)
  months = [first, first + 1, *later]
  return np.array([at[m] for m in months]) if at.keys() >= {*months} else None


def between(T, month=None):
  """Designs that score the rules between expiries: {name: (kept, held out)},
  as positions in the increasing maturities T.

  - one-out: every third expiry is held out, from the third on, never the
    last;
  - monthlies: the standard monthly expiries, those with a `month` as in
    `cycle`, are kept, and every second one of the others between them is held
    out;
  - cycle-C, C from 1 to 3: the same with the four expiries of `cycle`;
  - thin-S, S in SPACINGS: from the first expiry on, the next one at least S
    further in log sqrt(T) is kept, and every second one of the others before
    the last kept is held out.

  A design needs three kept expiries and one held out, else it is left
  out."""
  T = np.asarray(T, float)
  at = np.arange(len(T))
  kept = {"one-out": np.setdiff1d(at, at[2:-1:3])}
  if month is not None:
    month = np.asarray(month)
    kept["monthlies"] = at[month >= 0]
    found = {f"cycle-{c}": cycle(T, month, c) for c in (1, 2, 3)}
    kept |= {name: keep for name, keep in found.items() if keep is not None}
  for s in SPACINGS:
    keep = [0]
    for i in at[1:]:
      if 0.5 * np.log(T[i] / T[keep[-1]]) >= s:
        keep.append(i)
    kept[f"thin-{s}"] = np.array(keep)
  out = {}
  for name, keep in kept.items():
    if len(keep) < 3:
      continue
    held = np.setdiff1d(at[keep[0] : keep[-1]], keep)
    held = held if name == "one-out" else held[::2]
    if len(held):
      out[name] = keep, held
  return out


def all_splits(groups, expiries):
  return (
    strike_blocks(groups) + wings(groups) + interior_expiries(groups, expiries)
  )
