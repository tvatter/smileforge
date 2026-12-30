"""The smiles of the runs once more: points 13 to 15 of the additions to
docs/paper/protocol.md, which need more of them than a run stores.

`run` fits every chain again as rules_run.py and stocks.py do, in the main
clock of the data set, and writes a row for each pair of neighboring smiles
into RESULTS/rules-log-DATASET.parquet:

- `log`, the `condition` for averages of log V along rays, and `reach_quoted`
  and `ok_quoted` of rules.conditions, that for averages of V, all on the rays
  between the quotes of both smiles;
- `slowest`, where the total variance of the rule `white` grows least between
  quoted strikes, and why, among the places at which the two smiles have no
  arbitrage of their own (`clean`);
- `falls`, by how much it falls, and `forced`, whether the quotes alone say so;
- the number of quotes of both, `n0` and `n1`.

`report` writes the shares of the pairs that satisfy each condition, the sizes
of the falls, and the counts of the pairs of single stocks on which `white`
fails, into RESULTS/rules-log, and with --tex the rows of the paper's tables.
If RESULTS has the run of a data set too, both must have the same pairs with
the same `reach_quoted`, and all falls of the run have to be found (`agree`).
The reports on the run then count the falls of this file (rules_report.finer).

    python -m experiments.benchmark.rules_log run DATASET ... [--workers N]
        [--out RESULTS] [--limit N]
    python -m experiments.benchmark.rules_log report [--out RESULTS]
        [--tex DIR]

DATASET is one of those of `rules` (__main__.py), or `stocks`.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DATA
from . import __main__ as cli
from . import rules_tex, stocks
from .report import fmt
from .rules import (
  around,
  conditions,
  shared_rays,
  strike_at,
  strikes_on,
)
from .rules_report import SIZES, cycles
from .rules_run import MAIN, SECOND, chains, clocks, smiles_of

FITS = (MAIN, SECOND)
FAR = np.geomspace(1, 60, 500)  # beyond the last knot, in multiples of it
CONVEX = 1e-6  # half of (V^2)'' may be this far below 0: the solver of CVI
# The first and the last of equal entries in a sorted array (searchsorted).
SIDES = ("left", 0), ("right", 1)
# The columns of `falls` and `forced`.
SIZED = ("fall", "fall_z", "half", "forced")
# The classes of point 14: theta, and the days to both expiries.
THETA = (
  [-np.inf, 0.1, 0.25, 0.5, 1, np.inf],
  ["<0.1", "0.1-0.25", "0.25-0.5", "0.5-1", ">1"],
)
EARLIER = [0, 3.5, 7.5, 14.5, np.inf], ["<=3d", "4-7d", "8-14d", ">14d"]
LATER = [0, 14.5, 30.5, np.inf], ["<=14d", "15-30d", ">30d"]


def grid(smile):
  """Strikes on the knots, between them and far into both wings."""
  z = np.asarray(smile.family.knots)
  at = np.linspace(0, len(z) - 1, 128 * (len(z) - 1) + 1)
  cells = np.interp(at, np.arange(len(z)), z)
  z = np.r_[cells, z - 1e-9, z + 1e-9, z[0] * FAR, z[-1] * FAR]
  return smile.a * np.unique(z)


def bound(h):
  """The bound of (C) on V^2 on a ray with h = 1 - k V'/V > 0."""
  low = 4 * np.exp(1 - 1 / np.minimum(h, 1))
  return np.where(h >= 1, 8 * h / (h * h - 2 * h + 3), low)


def steepest(v, t):
  """The largest v t over the weights s in [0, 1], where v is the geometric and
  t the arithmetic mean of the two values v and t, all t >= 0. The logarithm
  of v t is concave in s, so this is at an end or where its slope is zero."""
  (v0, v1), (t0, t1) = v, t
  rate, step = np.log(v1 / v0), t1 - t0
  with np.errstate(divide="ignore", invalid="ignore"):
    top = np.nan_to_num(-1 / rate - t0 / step, posinf=0, neginf=0)

  def at(s):
    return v0 ** (1 - s) * v1**s * (t0 + s * step)

  return np.maximum.reduce([at(s) for s in (0.0, 1.0, np.clip(top, 0, 1))])


def condition(lo, hi):
  """The condition for averages of log V along rays, over a grid of the rays
  between the quotes of both smiles. On a ray y = k / V let v(y) be the V of a
  smile, t = v'/v and h = 1 - k V'/V = 1 / (1 + y t). The ray satisfies (C) if
  V^2 <= bound(h) for both smiles, and (W) if V rises away from the money in
  both, both V^2 are convex in k, and (v t)^2 / 4 + max(t0^2, t1^2) <= 1 for
  every weight.

  Returns the largest left side over its bound, of (C) or of (W), whichever is
  smaller on a ray, and -inf without such a ray. The condition holds if it is
  at most 1."""
  both, y = shared_rays(lo, hi), []
  if both is None:
    return -np.inf
  for q in (lo, hi):
    first, last = strikes_on(q, both)
    k = grid(q)
    k = np.r_[first, k[(k > first) & (k < last)], last]
    y.append(k / q.jet(k)[0])
  y = np.unique(np.clip(np.concatenate(y), *both))
  side = np.where(y < 0, -1.0, 1.0)
  v, t, bell, wings = [], [], np.zeros(len(y)), np.ones(len(y), bool)
  for q in (lo, hi):
    k = np.clip(y * q.atm, *around(q))
    a, p, c = q.jet(strike_at(q.jet, y, k, ends=around(q)))
    h = 1 - y * p
    v.append(a)
    t.append(side * p / h)
    bell = np.maximum(bell, a * a / bound(h))
    wings &= (t[-1] >= -1e-12) & (p * p + a * c >= -CONVEX)
  t = [np.maximum(x, 0) for x in t]
  wing = steepest(v, t) ** 2 / 4 + np.maximum(*t) ** 2
  return float(np.minimum(bell, np.where(wings, wing, np.inf)).max())


def g_of(smile, k):
  """Durrleman's g at the strikes k, which has the sign of the density."""
  v, p, c = smile.jet(k)
  return (1 - k * p / v) ** 2 - (v * p) ** 2 / 4 + v * c


def margins(lo, hi, strikes):
  """What a rule that reads lo at the first and hi at the second of the
  `strikes` has left before it finds arbitrage of the smiles there: V of hi
  minus that of lo at both strikes, and g of each smile at its own. Without
  arbitrage all four are at least zero (`clean`, as in rules.densities)."""
  rows = [hi.jet(k)[0] - lo.jet(k)[0] for k in strikes]
  return np.array([*rows, g_of(lo, strikes[0]), g_of(hi, strikes[1])])


def clean(lo, hi, strikes):
  """Whether the smiles have no arbitrage at the `strikes` (`margins`)."""
  return (margins(lo, hi, strikes) >= 0).all(axis=0)


def growth(x, lo, hi):
  """The two parts of d log V^2 / d log t of the rule `white` at a fixed
  strike, for each x = k / sqrt(t): the growth of V^2 from lo to hi at equal x
  in log t, and -x/2 d log V^2 / dx, a row for each of the weights s = 0 and
  s = 1, in between which it is affine."""
  root = [np.sqrt(q.time) for q in (lo, hi)]
  (v0, p0, _), (v1, p1, _) = (q.jet(x * r) for q, r in zip((lo, hi), root))
  rise = 2 * np.log(v1 / v0) / np.log(hi.time / lo.time)
  return rise, np.array([-x * root[0] * p0 / v0, -x * root[1] * p1 / v1])


def edges(use, good, bad):
  """The last points at which `use` holds between the points `good`, where it
  does, and `bad`, where it does not, by bisection."""
  for _ in range(60):
    middle = (good + bad) / 2
    yes = use(middle)
    good, bad = np.where(yes, middle, good), np.where(yes, bad, middle)
  return good


def places(lo, hi):
  """The x = k / sqrt(t) at which the rule `white` reads both smiles between
  their quotes and `clean`, in increasing order: a dense grid, with both ends
  of every interval of such x up to rounding. A fall is often confined to a
  thin sliver next to such an end, where the two smiles meet. An interval can
  also lie between two points of the grid, if one of the `margins` becomes
  positive and another one negative there, so every change of sign counts.
  Returns x and the number of the interval that each belongs to."""
  root = [np.sqrt(q.time) for q in (lo, hi)]
  first, last = np.array([q.quoted / r for q, r in zip((lo, hi), root)]).T
  first, last = first.max(), last.min()
  if first > last:
    return np.zeros(0), np.zeros(0, int)

  def signs(x):
    return margins(lo, hi, [x * r for r in root]) >= 0

  x = np.concatenate([grid(q) / r for q, r in zip((lo, hi), root)])
  x = np.r_[x[(x > first) & (x < last)], np.linspace(first, last, 801)]
  x = np.unique(x)
  yes = signs(x)
  which, i = np.nonzero(yes[:, 1:] != yes[:, :-1])
  here = yes[which, i]
  ends = edges(
    lambda x: signs(x)[which, np.arange(len(x))],
    np.where(here, x[i], x[i + 1]),
    np.where(here, x[i + 1], x[i]),
  )
  # These ends, on the side where the margin is positive, and a point between
  # each two neighbors.
  x = np.union1d(x, ends)
  j = np.searchsorted(x, ends)
  sides = [(x[k - 1] + x[k]) / 2 for k in (j[j > 0], j[j < len(x) - 1] + 1)]
  x = np.unique(np.concatenate([x, *sides]))
  ok = signs(x).all(axis=0)
  part = np.cumsum(~ok)  # the same for all clean x without another in between
  i = np.flatnonzero(ok[1:] != ok[:-1])
  good, bad = np.where(ok[i], [x[i], x[i + 1]], [x[i + 1], x[i]])
  ends = part[np.where(ok[i], i, i + 1)]
  good = edges(lambda x: signs(x).all(axis=0), good, bad)
  x, part = np.r_[x[ok], good], np.r_[part[ok], ends]
  x, i = np.unique(x, return_index=True)
  return x, part[i]


def slowest(lo, hi, at=None):
  """Where d log V^2 / d log t of the rule `white` is least at a fixed strike,
  over all weights s and the `places` x (at, if known): the least on their
  grid, then closer to its lowest dips. It is affine in s, and so least at one
  of the two expiries.
  It is the sum of `rise` and `slide`, the two parts of `growth`. `z` is
  k / V(0) of lo at this x, and `theta` the `rise` at the money. `growth`, the
  sum, is inf without such an x."""
  x, part = places(lo, hi) if at is None else at
  out = dict(theta=2 * np.log(hi.atm / lo.atm) / np.log(hi.time / lo.time))
  if not len(x):
    return out | dict(growth=np.inf)

  def least(x):
    return np.add(*growth(x, lo, hi)).min(axis=0)

  # The neighbors of each x in its interval, or x itself at an end.
  g, same = least(x), part[1:] == part[:-1]
  before = np.where(np.r_[False, same], np.r_[x[0], x[:-1]], x)
  after = np.where(np.r_[same, False], np.r_[x[1:], x[-1]], x)
  low = np.r_[np.inf, g, np.inf]
  i = np.flatnonzero((g <= low[:-2]) & (g <= low[2:]))
  i = i[np.argsort(g[i])[:16]]
  best, a, b = x[i], before[i], after[i]
  for _ in range(6):
    y = np.vstack([np.linspace(a, b, 9), best])
    j = least(y).argmin(axis=0)
    best, step = y[j, np.arange(len(i))], (b - a) / 8
    a, b = np.maximum(a, best - step), np.minimum(b, best + step)
  best = best[[least(best).argmin()]]
  rise, slides = growth(best, lo, hi)
  j = int(slides[:, 0].argmin())
  return out | dict(
    growth=rise[0] + slides[j, 0],
    rise=rise[0],
    slide=slides[j, 0],
    s=float(j),
    z=best[0] * np.sqrt(lo.time) / lo.atm,
  )


class Rule:
  """V of the rule `white` between two expiries with the clock times `times`
  and the calendar times T, from their V as functions of k, at the weight s of
  the second one and a fixed strike k."""

  def __init__(self, times, T, v0, v1):
    self.times, self.T, self.both = times, T, (v0, v1)

  def strikes(self, s, k):
    """The strikes at which it reads the two expiries."""
    t = self.times[0] ** (1 - s) * self.times[1] ** s
    return [k * np.sqrt(x / t) for x in self.times]

  def __call__(self, s, k):
    a, b = (np.log(v(x)) for v, x in zip(self.both, self.strikes(s, k)))
    return np.exp((1 - s) * a + s * b)

  def root(self, s):
    """The square root of the calendar time at s, which is taken to be linear
    in the clock between the two expiries."""
    t0, t1 = self.times
    u = (t0 ** (1 - s) * t1**s - t0) / (t1 - t0)
    return np.sqrt((1 - u) * self.T[0] + u * self.T[1])


def lines(q, T, side):
  """V of the quotes q of an expiry at one side of the spread, `iv_bid` or
  `iv_ask`, joined by straight lines, and nan beyond them."""
  k, v = q.k.to_numpy(), q[side].to_numpy() * np.sqrt(T)

  def at(x):
    inside = (x > k[0] - 1e-12) & (x < k[-1] + 1e-12)
    return np.where(inside, np.interp(x, k, v), np.nan)

  return at


def falls(lo, hi, T, quotes, at=None):
  """The largest fall of the total variance of `white` between two dates of the
  gap at a fixed strike, in points of volatility at the later date:
  (V(t, k) - V(t', k)) / sqrt(t') for t < t', where the smiles are `clean` and
  both expiries are read between their quotes at all dates from t to t'. `fall`
  is nan if there are none, `fall_z` its strike over the V(0) of the rule at the
  later date, and `half` half the distance between the rule with both smiles at
  the ask and at the bid there.

  At a fixed strike x = k / sqrt(t) moves towards the money with time, so the
  dates from t to t' are fine if x stays in one interval of the `places` (at,
  if known). The search takes every x of their grid at which the variance can
  fall as the start of a path, 16 of the dates t at which it does and 25
  lengths of the path, then comes closer to the largest falls."""
  times = lo.time, hi.time
  rule = Rule(times, T, *(lambda k, q=q: q.jet(k)[0] for q in (lo, hi)))
  length = np.log(times[1] / times[0])
  x, part = places(lo, hi) if at is None else at
  if not len(x):
    return {}
  # The ends of the interval of each x: that towards the money, or the money
  # itself, where a path ends at the latest, and the other one.
  a, b = (x[np.searchsorted(part, part, end) - n] for end, n in SIDES)
  near = np.maximum(np.where(x > 0, a, -b), 0)
  far = np.where(x > 0, b, -a)

  def falling(x):
    return np.add(*growth(x, lo, hi)).min(axis=0) < 0

  def fall(x, s, share, near):
    """The fall on the path from x at the weight s over this share of the
    longest one, with its strike and the weight at its end."""
    with np.errstate(divide="ignore"):
      most = np.minimum(1 - s, 2 * np.log(np.abs(x) / near) / length)
    end = s + share * most
    k = x * np.sqrt(times[0]) * np.exp(s * length / 2)
    return (rule(s, k) - rule(end, k)) / rule.root(end), k, end

  use = falling(x) & (x != 0)
  if not use.any():
    return {}
  # More starts from the last x at which the variance falls to the next one: a
  # sliver may have a single x of the grid.
  i = np.flatnonzero((part[1:] == part[:-1]) & (use[1:] != use[:-1]))
  good, bad = np.where(use[i], [i, i + 1], [i + 1, i])
  more = np.linspace(edges(falling, x[good], x[bad]), x[good], 9)[:-1]
  near, far = (np.r_[z[use], np.tile(z[good], len(more))] for z in (near, far))
  x = np.r_[x[use], more.ravel()]
  first, last = np.add(*growth(x, lo, hi))
  # The weights at which the variance falls: the growth is affine in them.
  with np.errstate(divide="ignore", invalid="ignore"):
    zero = first / (first - last)
  a, b = np.where(first < 0, 0, zero), np.where(last < 0, 1, zero)
  step = (b - a) / 16
  s = (a + step * np.arange(16)[:, None])[:, None]
  share = np.geomspace(1e-6, 1, 25)[:, None]
  drop = fall(x, s, share, near)[0]
  top = drop.reshape(-1, len(x))
  i = np.argsort(-top.max(axis=0))[:16]
  a, b = np.unravel_index(top[:, i].argmax(axis=0), drop.shape[:2])
  x, near, far, step = x[i], near[i], far[i], step[i]
  s, share = s[a, 0, i], share[b, 0]
  each, t = np.arange(len(i)), np.linspace(-1, 1, 9)
  size, middle = np.ones(len(i)), np.ravel_multi_index((4, 4, 4), (9, 9, 9))
  for _ in range(40):
    # Steps of one size: the path that ends with its interval at the later
    # expiry stays such a path if x and s move together.
    y = np.abs(x) * np.exp(size * 2 * step * length * t[:, None])
    y = np.sign(x) * np.clip(y, near, far)
    w = np.clip(s + size * 4 * step * t[:, None], 0, 1)[:, None]
    f = np.minimum(share * np.exp(size * t[:, None]), 1)[:, None, None]
    drop = fall(y, w, f, near)[0].reshape(-1, len(i))
    top = drop.argmax(axis=0)
    stay = drop[top, each] <= drop[middle]
    n, m, j = np.unravel_index(np.where(stay, middle, top), (9, 9, 9))
    x, s, share = y[j, each], w[m, 0, each], f[n, 0, 0, each]
    size = np.where(stay, size / 3, size)
  drop, k, end = fall(x, s, share, near)
  i = [drop.argmax()]
  drop, k, end = drop[i], k[i], end[i]
  z = k / rule(end, np.zeros(1))
  ask, bid = (
    Rule(times, T, *(lines(q, x, side) for q, x in zip(quotes, T)))
    for side in ("iv_ask", "iv_bid")
  )
  half = 50 * (ask(end, k) - bid(end, k)) / rule.root(end)
  return dict(fall=100 * drop[0], fall_z=z[0], half=half[0])


def forced(times, T, quotes):
  """The largest fall, in the unit of `falls`, that remains with the rule at the
  bid at the earlier date and at the ask at the later one, positive if every
  pair of smiles between bid and ask has one. One date is that of an expiry
  and the strike k one of its quotes. At the other date the rule reads the
  same expiry at another of its quotes, further out for an earlier date, and
  the other expiry between its quotes, by straight lines. -inf without such
  strikes."""
  bid, ask = (
    Rule(times, T, *(lines(q, x, side) for q, x in zip(quotes, T)))
    for side in ("iv_bid", "iv_ask")
  )
  length, best = np.log(times[1] / times[0]), -np.inf
  for end, q in enumerate(quotes):
    for side in (-1, 1):
      k = q.k.to_numpy()[side * q.k.to_numpy() > 0]
      k, other = k[:, None], k[None]
      # The date at which the rule reads this expiry at `other`.
      s = end + 2 * np.log(k / other) / length
      ok = (s >= 0) & (s <= 1) & (k != other)
      if ok.any():
        k, s = np.broadcast_to(k, s.shape)[ok], s[ok]
        at = np.full(len(s), float(end))
        if end:
          drop = (bid(s, k) - ask(at, k)) / np.sqrt(T[1])
        else:
          drop = (bid(at, k) - ask(s, k)) / bid.root(s)
        best = np.fmax(best, np.fmax.reduce(drop, initial=-np.inf))
  return 100 * float(best)


def pairs(smiles, T, quotes):
  """A row for each pair of neighbors in `smiles`, whose expiries are the
  calendar times T away and have the frames `quotes`, with `falls` and `forced`
  where `white` fails."""
  rows = []
  for i, (lo, hi) in enumerate(pairwise(smiles)):
    ends, two = T[i : i + 2], quotes[i : i + 2]
    row = dict(T0=ends[0], T1=ends[1], n0=len(two[0]), n1=len(two[1]))
    at = places(lo, hi)
    row |= dict(log=condition(lo, hi)) | slowest(lo, hi, at)
    seen = conditions(lo, hi)
    row |= {name: seen[name] for name in ("reach_quoted", "ok_quoted")}
    row |= dict.fromkeys(SIZED, np.nan)
    if row["growth"] < -SIZES[0]:
      two = [q[(q.iv_bid > 0) & (q.iv_ask > 0)].sort_values("k") for q in two]
      if min(map(len, two)) > 1:
        row |= falls(lo, hi, ends, two, at)
        row["forced"] = forced((lo.time, hi.time), ends, two)
    rows.append(row)
  return rows


def fitted(t, tau, T, designs, fits, head):
  """The rows of `pairs` for the chains `designs`, {name: expiries kept}, from
  the quotes t, the clock times tau and the calendar times T by expiry."""
  rows, quotes = [], dict(iter(t.groupby("e")))
  for design, e in designs.items():
    q = t[t.e.isin(e)]
    for fit in fits:
      try:
        s = smiles_of(fit, q, tau[q.e])
      except (ValueError, ArithmeticError):  # without a solution, as in the run
        continue
      at = head | dict(design=design, fit=fit)
      new = pairs(s, T[e], [quotes[j] for j in e])
      rows += [at | row for row in new]
  return rows


def score(market, key):
  """The rows of a snapshot of an index or a coin."""
  prep, t, e, designs = chains(market)
  clock, tau = next(iter(clocks(market).items()))
  if (np.diff(tau[e]) <= 0).any():  # two expiries at one time
    return []
  head = dict(
    snapshot=key,
    day=f"{market.snapshot:%Y%m%d}",
    underlying=market.underlying,
    clock=clock,
  )
  designs = {name: e[kept] for name, (kept, _) in designs.items()}
  return fitted(t, tau, prep.T, designs, FITS, head)


def score_stock(df, a, window):
  """The rows of a close of a single stock, with the calls."""
  prep, t, tau, x, head, designs = stocks.chains(df, a, window, "calls")
  e = np.flatnonzero(x.use)
  designs = {name: e[kept] for name, (kept, _) in designs.items()}
  return fitted(t, tau, prep.T, designs, FITS, head)


def _worker(job):
  key, *stock = job
  if stock:
    try:
      return score_stock(pd.read_parquet(DATA / key), *stock)
    except ValueError:  # no usable chain, as in the run
      return []
  return score(cli.load(key), key)


def run(dataset, out, workers=6, limit=None):
  """Write the rows of a data set into the directory out."""
  path = Path(out) / f"rules-log-{dataset}.parquet"
  if path.exists():
    raise FileExistsError(path)
  if dataset == "stocks":
    jobs = stocks.jobs()[:limit]
  else:
    jobs = [(key,) for key in cli.keys(dataset)[:limit]]
  cli.check_manifest([key for key, *_ in jobs])
  with ProcessPoolExecutor(workers) as pool:
    rows = [row for part in pool.map(_worker, jobs) for row in part]
  path.parent.mkdir(parents=True, exist_ok=True)
  pd.DataFrame(rows).to_parquet(path, index=False)
  print(f"{len(jobs)} snapshots, {len(rows)} pairs -> {path}", flush=True)


def shares(g, by):
  """By level of the columns `by` of the pairs g, the share of them that
  satisfies the condition for averages of V along rays (`rays`), and that for
  averages of log V (`log`)."""
  each = g.assign(rays=g.ok_quoted, log=g.log <= 1).groupby(by, observed=True)
  return each[["rays", "log"]].mean().assign(pairs=each.size())


def fall_sizes(g, by):
  """By level of the columns `by` of the pairs g: how many there are and on how
  many the total variance of `white` falls (`fail`); the median and the largest
  of the falls of these pairs, in points of volatility; the median of half the
  spread there (`half`) and the share of the falls that are larger (`above`),
  both over the pairs that have a spread there; the pairs with quotes at strikes
  that allow the question of `forced` (`asked`), and those on which the quotes
  force a fall."""
  g = g.assign(fail=g.growth < -SIZES[0], above=g.fall > g.half)
  each = g.groupby(by, observed=True)
  out = each[["fail"]].sum().assign(pairs=each.size())
  size = g[g.fail].groupby(by, observed=True).fall
  out["median"], out["max"] = size.median(), size.max()
  seen = g[g.fail & g.half.notna()].groupby(by, observed=True)
  out = out.join(seen[["half"]].median()).join(seen[["above"]].mean())
  g = g.assign(asked=np.isfinite(g.forced), forced=g.forced > 0)
  return out.join(g.groupby(by, observed=True)[["asked", "forced"]].sum())


def one_each(g):
  """The pairs g of single stocks with one fit, each pair of expiries of a
  close once: from the design in which the total variance of `white` grows
  least, as in rules_report.distinct."""
  g = g.sort_values("growth", kind="stable")
  return g.drop_duplicates(["symbol", "day", "T0", "T1"])


def classes(g):
  """The pairs g of single stocks with the classes of point 14."""
  return g.assign(
    fail=g.growth < -SIZES[0],
    steep=pd.cut(g.theta, THETA[0], labels=THETA[1]),
    first=pd.cut(365 * g.T0, EARLIER[0], labels=EARLIER[1]),
    second=pd.cut(365 * g.T1, LATER[0], labels=LATER[1]),
  )


def failures(g, by):
  """By level of the columns `by`: the pairs g (`classes`), those on which the
  total variance of `white` falls between quoted strikes, their share, and the
  medians over them of theta and of the parts of `slowest`."""
  each = g.groupby(by, observed=True)
  bad = g[g.fail].groupby(by, observed=True)
  out = pd.DataFrame(
    dict(pairs=each.size(), fail=each.fail.sum(), share=each.fail.mean())
  )
  return out.join(bad[["theta", "rise", "slide", "growth", "z"]].median())


def sides(g, old):
  """The pairs g (`one_each`, `classes`) on which `white` fails, below and above
  the money by window: how many (`fail`), how many of them the main fit to
  the options out of the money has too (`otm`), and on how many it fails as well
  (`both`). Below the money the calls are in the money, and their quotes are
  wide. old: the checks of the run."""
  at = ["symbol", "day", "T0", "T1"]
  least = old[old.fit == f"{MAIN}-otm"].groupby(at).growth_inner_white.min()
  g = g[g.fail].join(least, on=at)
  g = g.assign(
    side=np.where(g.z < 0, "below", "above"),
    otm=g.growth_inner_white.notna(),
    both=g.growth_inner_white < -SIZES[0],
  )
  each = g.groupby(["window", "side"])
  return each[["fail", "otm", "both"]].sum()


def agree(g, old):
  """Stop unless the pairs g are those of the run that stored the checks `old`,
  and unless `white` fails on all pairs on which it does there. The solver
  behind both fits stops at an accuracy, so the smiles depend a little on the
  machine.

  Returns the largest relative difference of `reach_quoted`, and the number of
  pairs on which `white` fails in g and in `old`: the search of
  rules.densities is the coarser one."""
  at = [c for c in ("snapshot", "symbol", "announcement", "window") if c in g]
  at += ["day", "clock", "design", "fit", "T0", "T1"]
  old = old[old.fit.isin(g.fit.unique()) & old.clock.isin(g.clock.unique())]
  what = "reach_quoted"
  both = g[[*at, what, "growth"]].merge(
    old[[*at, what, "growth_inner_white"]],
    on=at,
    how="outer",
    suffixes=("", "_old"),
  )
  off = (both[what] / both[f"{what}_old"] - 1).abs()
  if off.isna().any():
    n = f"{off.isna().sum()} of {len(both)}"
    raise ValueError(f"{n} pairs differ from those of the run")
  new, run = (both[c] < -SIZES[0] for c in ("growth", "growth_inner_white"))
  if (run & ~new).any():
    raise ValueError(f"{(run & ~new).sum()} falls of the run are not found")
  return off.max(), int(new.sum()), int(run.sum())


def report(out, tex=None):
  """The tables of the files that `run` has written into the directory out."""
  out, tables = Path(out), {}
  found = sorted(out.glob("rules-log-*.parquet"))
  data = {f.stem.removeprefix("rules-log-"): pd.read_parquet(f) for f in found}
  for ds, g in data.items():
    folder = out / ("stocks" if ds == "stocks" else f"rules-{ds}")
    if (folder / "gaps.parquet").exists():
      old = pd.read_parquet(folder / "gaps.parquet")
      off, new, run = agree(g, old)
      print(
        f"{ds}: the {len(g)} pairs of the run, within {off:.1%}; the total "
        f"variance of `white` falls on {new}, {run} of them in the run"
      )
      if ds == "stocks":
        g = classes(one_each(g[g.fit == MAIN]))
        tables["stocks_sides"] = sides(g, old)
  by = ["fit", "design"]
  parts = {ds: shares(cycles(g), by) for ds, g in data.items()}
  tables["condition"] = pd.concat(parts, names=["data"])
  for fit, name in ((MAIN, "falls"), (SECOND, f"falls_{SECOND}")):
    parts = {ds: cycles(g[g.fit == fit]) for ds, g in data.items()}
    if "stocks" in parts:
      parts["stocks"] = one_each(parts["stocks"]).assign(design="each pair")
    parts = {ds: fall_sizes(g, ["design"]) for ds, g in parts.items() if len(g)}
    if parts:
      tables[name] = pd.concat(parts, names=["data"])
  if "stocks" in data:
    g = data["stocks"]
    g = classes(g[g.fit == MAIN])
    tables["stocks_designs"] = failures(g, ["window", "design"])
    g = one_each(g)
    tables["stocks_windows"] = failures(g, ["window"])
    tables["stocks_theta"] = failures(g, ["window", "steep"])
    tables["stocks_dates"] = failures(g, ["window", "first", "second"])
  dest = out / "rules-log"
  dest.mkdir(exist_ok=True)
  for name, tab in tables.items():
    tab.to_csv(dest / f"{name}.csv")
  text = [x for name, tab in tables.items() for x in (f"## {name}\n", fmt(tab))]
  (dest / "LOG.md").write_text("\n".join(text) + "\n")
  print(f"wrote {dest}")
  if tex:
    rules_tex.write_log(tables, tex)
    print(f"wrote {tex}")


def main(argv=None):
  ap = argparse.ArgumentParser(prog="python -m experiments.benchmark.rules_log")
  ap.add_argument("cmd", choices=("run", "report"))
  ap.add_argument("data", nargs="*")
  ap.add_argument("--out", default=DATA / "results")
  ap.add_argument("--tex", help="directory for the rows of the paper's tables")
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--limit", type=int)
  a = ap.parse_args(argv)
  if a.cmd == "report":
    return report(a.out, a.tex)
  for ds in a.data:
    run(ds, a.out, a.workers, a.limit)


if __name__ == "__main__":
  main()
