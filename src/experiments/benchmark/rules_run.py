"""Score the rules between expiries (rules.py) at expiries hidden from a fit.

For each snapshot, clock, design (splits.between) and fit: fit the kept
expiries, then price the quotes of every held-out expiry from the fitted
smiles of its two neighbors, under every rule and three times: with the
at-the-money total variance linear in the clock (err), a power of the clock
(power), and that of the held-out expiry itself, cut to the range of its
neighbors (own), which leaves the error in the shape of the smile only. The
error of a quote is its distance outside the spread, in half-spreads, the
half-spread at least half a tick. The columns mid_ have the distance to the
mid price instead, also in half-spreads; the columns vol_ the distance outside
the spread in points of volatility, over the n_vol quotes whose bid has an
implied volatility; and the columns in_ the number of quotes inside the
spread. A rule that does not converge has nan for the quotes concerned, and so
in its sums.

A held-out expiry keeps its own forward and discount, as if they were quoted:
the rules interpolate volatility, not forwards.

The smiles are those of the fits CVI (`cvi`) and raw SVI (`svi`), as they come
out of the fit. Nothing looks for arbitrage in them, changes them or refuses
them, so two neighbors can cross. The fit `none` has no model: straight lines
join the mids of each kept expiry (rules.Lines), and only `rays` and `strike`
are scored, at the quotes that both read between the quotes of the two
neighbors.

The indexes and the coins run on two clocks: first trading time, in which
closed days count nothing for an index and weekends count less for a coin,
then calendar time, for an index with the design one-out only. Other markets
run on calendar time. The design `all` fits every expiry and holds out
none; it gives V and its first two derivatives at the money. For every gap
between kept expiries, of every fit but `none`, the run stores the theorem's
conditions, the least density of the rule `rays` in between, and the negative
densities and the falls of the total variance of all rules that average at a
common coordinate, each only where the two smiles have no arbitrage of their
own (rules.conditions, rules.violations, rules.densities).

A run can be restricted to some of the rules, which saves most of its time, and
to some of the fits and designs. MAIN is the fit of the paper's results, and
SECOND the one that repeats them.

A run writes four tables into a new directory: errors (a row per held-out
expiry, region of strikes and rule, with sums over quotes), gaps (a row per
gap and fit), fits (a row per fit, failed ones included) and smiles (a row
per expiry of the design `all`).
"""

import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import smileforge.cvi

from . import black
from .models import _train
from .prep import COINS, INDEXES, premium, prepare, trading_time, weekend_time
from .rules import (
  RULES,
  Lines,
  Smile,
  conditions,
  densities,
  violations,
)
from .splits import between
from .svi import fit_svi

MAIN, SECOND = "cvi", "svi"


class _Fitted(Exception):
  """The solution of a fit of the library: the times, a row of parameters for
  each expiry and their family of splines."""


def _solution(times, rows, family, *_):
  raise _Fitted(times, rows, family)


def cvi(quotes):
  """The smiles of fit_cvi with the settings of its paper, as its program finds
  them. The library would go on to check them for arbitrage and change them
  (smileforge.build), which is not part of CVI."""
  with mock.patch.object(smileforge.cvi, "build_surface", _solution):
    try:
      smileforge.fit_cvi(quotes)
    except _Fitted as found:
      times, rows, family = found.args
      return [Smile(family, x, time=float(t)) for x, t in zip(rows, times)]
  raise AssertionError("fit_cvi without build_surface")


FITS = {
  "cvi": (cvi, ["mid_iv", "iv_bid", "iv_ask"]),
  "svi": (fit_svi, ["mid_iv", "iv_bid", "iv_ask"]),
  "none": (None, []),
}
MIN_QUOTES = 12  # an expiry with fewer is left out of the snapshot
REGIONS = ("core", "shoulder", "wing")  # |z| <= 1, <= 2.5 and beyond
LEVELS = ("err", "power", "own")
TABLES = ("errors", "gaps", "fits", "smiles")


def clocks(market):
  """Time to each expiry under each clock, the main one first."""
  calendar = market.expiries["T"].to_numpy()
  if market.underlying in INDEXES:
    return {"trading": trading_time(market), "calendar": calendar}
  if market.underlying in COINS:
    return {"trading": weekend_time(market), "calendar": calendar}
  return {"calendar": calendar}


def level_between(w0, w1, times, tau):
  """At-the-money total variance at the clock time tau between w0 and w1 at
  the two `times`: linear in the clock, and a power of it."""
  u = (tau - times[0]) / (times[1] - times[0])
  s = np.log(tau / times[0]) / np.log(times[1] / times[0])
  return (1 - u) * w0 + u * w1, w0 ** (1 - s) * w1**s


def distances(prep, idx, o):
  """Distances of the normalized prices o from the quotes of the target rows
  idx, by the prefix of their columns: outside the spread in half-spreads, to
  the mid in half-spreads, and outside the spread in points of volatility,
  which needs a bid that has an implied volatility."""
  t, p = prep.t.iloc[idx], premium(prep, idx, o)
  bid, ask, tick = (t[c].to_numpy() for c in ("bid", "ask", "tick"))
  half = np.maximum((ask - bid) / 2, tick / 2)
  out = np.maximum.reduce([bid - p, np.zeros(p.shape), p - ask])
  mid = np.abs(p - (bid + ask) / 2)
  # Only a price outside needs its volatility: 0 if it is too small for one.
  k, T, low, high = (t[c].to_numpy() for c in ("k", "T", "iv_bid", "iv_ask"))
  far = out > 0
  k, T = (np.broadcast_to(x, o.shape)[far] for x in (k, T))
  iv = np.where(np.isnan(out), np.nan, low)
  iv[far] = np.sqrt(np.nan_to_num(black.implied_w(k, o[far])) / T)
  # An ask above the prices of all volatilities bounds nothing.
  vol = np.fmax(np.maximum(low - iv, 0), iv - high)
  return {"": out / half, "mid_": mid / half, "vol_": 100 * vol}


def totals(prep, e, idx, rules, o):
  """A row per region of strikes and rule, with the sums of its `distances`
  over the quotes idx of the expiry e. o has the normalized prices by level,
  rule and quote."""
  t, own = prep.t.iloc[idx], prep.sigma_star[e] ** 2 * prep.T[e]
  z = np.abs(t.k.to_numpy()) / np.sqrt(own)
  region = np.where(z <= 1, 0, np.where(z <= 2.5, 1, 2))
  d, has = distances(prep, idx, o), np.isfinite(t.iv_bid.to_numpy())
  m, every = len(REGIONS), np.ones(len(idx), bool)

  def sums(x, keep):
    """The sum of x over the quotes to keep, by level, rule and region."""
    add = [[np.bincount(region[keep], y[keep], m) for y in rows] for rows in x]
    return np.array(add)

  n, n_vol = (np.bincount(region[x], minlength=m) for x in (every, has))
  parts = {
    part: sums(x, has if part == "vol_" else every) for part, x in d.items()
  }
  parts["in_"] = sums(np.where(np.isnan(d[""]), np.nan, d[""] == 0), every)
  return [
    dict(
      region=REGIONS[j],
      rule=r,
      n=int(n[j]),
      n_vol=int(n_vol[j]),
      **{
        part + level: x[l, i, j]
        for part, x in parts.items()
        for l, level in enumerate(LEVELS)
      },
    )
    for i, r in enumerate(rules)
    for j in np.flatnonzero(n)
  ]


def score_expiry(prep, e, lo, hi, times, tau, rules=None):
  """Error sums of the rules, by default all, and of every region at the
  held-out expiry e, at clock time tau, between the smiles lo and hi of the
  clock times `times`. Two smiles without a model have `rays` and `strike`
  only, at the quotes that both rules read between those of lo and hi."""
  t = prep.t
  idx = np.flatnonzero((t.e == e) & np.isfinite(t.mid_iv))
  k = t.k.to_numpy()[idx]
  w0, w1 = lo.atm**2, hi.atm**2
  u = (tau - times[0]) / (times[1] - times[0])
  own = prep.sigma_star[e] ** 2 * prep.T[e]
  linear, power = level_between(w0, w1, times, tau)

  def price(rule, level):
    try:
      return RULES[rule](lo, hi, u, level, k)
    except ArithmeticError:  # it does not converge
      return np.full(k.shape, np.nan)

  bare = isinstance(lo, Lines)
  rules = ["rays", "strike"] if bare else rules or [*RULES]
  levels = linear, power, min(max(own, w0), w1)
  o = np.array([[price(r, level) for r in rules] for level in levels])
  if bare:
    v = np.sqrt(black.implied_w(k, o[:, 0]))
    both = (lo.covers(k, v) & hi.covers(k, v)).all(axis=0)
    idx, o = idx[both], o[:, :, both]
  at = dict(level=linear, power_level=power, own_level=own)
  at["cut"] = not w0 <= own <= w1
  return [row | at for row in totals(prep, e, idx, rules, o)]


def smiles_of(fit, q, times):
  """The smile that a fit gives each expiry of the quotes q, at the clock times
  `times`."""
  solve, cols = FITS[fit]
  if solve is None:
    return [Lines(x.k, x.mid_iv * x["T"] ** 0.5) for _, x in q.groupby("e")]
  scale = np.sqrt(q["T"].to_numpy() / times)[:, None]
  smiles = solve(np.c_[times, q.k, q[cols].to_numpy() * scale])
  for smile, (_, x) in zip(smiles, q.groupby("e"), strict=True):
    smile.quoted = np.array([x.k.min(), x.k.max()])
  return smiles


def reason(error):
  return f"{type(error).__name__}: {error}"[:200]


def monthlies(market):
  """For splits.between: 12 x year + month (1 to 12) of every expiry of an
  index that settles at the open, the standard monthly ones, and -1 for the
  others. None for another underlying."""
  if market.underlying not in INDEXES:
    return None
  opening = market.expiries.expiry_utc.dt.tz_convert("America/New_York").dt
  month = 12 * opening.year + opening.month
  return month.where(opening.hour < 12, -1).to_numpy()


def chains(market):
  """The prepared snapshot, its quotes, the expiries e with enough of them, and
  the designs {name: (kept, held out)}, as positions in e. The design `all`
  hides nothing."""
  prep = prepare(market, np.ones(len(market.groups), bool))
  t = _train(prep)
  count = t.groupby("e").size()
  e = count.index[count >= MIN_QUOTES].to_numpy()
  month = monthlies(market)
  designs = {"all": (np.arange(len(e)), np.zeros(0, int))}
  designs.update(between(prep.T[e], None if month is None else month[e]))
  return prep, t, e, designs


def score(market, key, rules=None, fits=None, designs=None):
  """The rows of errors, gaps, fits and smiles of one snapshot, for some rules,
  fits and designs or all."""
  prep, t, e, parts = chains(market)
  parts = {k: x for k, x in parts.items() if k in (designs or parts)}
  T, index = prep.T[e], market.underlying in INDEXES
  head = dict(
    snapshot=key,
    day=f"{market.snapshot:%Y%m%d}",
    underlying=market.underlying,
  )
  fits = fits or [*FITS]
  errors, gaps, found, smiles = [], [], [], []
  for c, (clock, time_to) in enumerate(clocks(market).items()):
    tau = time_to[e]
    tied = bool((np.diff(tau) <= 0).any())
    for (design, (kept, held)), fit in product(parts.items(), fits):
      if c and index and (design != "one-out" or fit not in (MAIN, SECOND)):
        continue
      if (design, fit) == ("all", "none"):
        continue
      at = dict(head, clock=clock, design=design, fit=fit)
      row = dict(at, kept=len(kept), held=len(held), ok=False, error="")
      found.append(row)
      if tied:
        row["error"] = "two expiries at one time"
        continue
      q = t[t.e.isin(e[kept])]
      times = pd.Series(tau, e).loc[q.e].to_numpy()
      t0 = time.perf_counter()
      try:  # a ValueError if the solver stops without a solution
        s = smiles_of(fit, q, times)
      except (ValueError, ArithmeticError) as error:
        row["error"] = reason(error)
        continue
      row["ms"] = (time.perf_counter() - t0) * 1e3
      new, checks = [], []
      try:
        for j in held:
          i = int(np.searchsorted(kept, j))
          ends = kept[i - 1 : i + 1]
          where = dict(at, e=int(e[j]), T=T[j], T0=T[ends[0]], T1=T[ends[1]])
          new += [
            dict(where, **x)
            for x in score_expiry(
              prep, e[j], s[i - 1], s[i], tau[ends], tau[j], rules
            )
          ]
        if fit != "none":
          for lo, hi, a, b in zip(s, s[1:], T[kept], T[kept][1:]):
            seen = conditions(lo, hi) | violations(lo, hi)
            seen |= densities(lo, hi, rules or RULES)
            checks.append(dict(at, T0=a, T1=b, **seen))
      except ArithmeticError as error:  # a check that does not converge
        row["error"] = reason(error)
        continue
      row.update(ok=True)
      errors += new
      gaps += checks
      if design == "all":
        for i, smile in enumerate(s):
          jet = np.concatenate(smile(np.zeros(1), True))
          jet = dict(zip(("atm", "slope", "curve"), jet))
          smiles.append(dict(at, e=int(e[i]), T=T[i], tau=tau[i], **jet))
  return errors, gaps, found, smiles


def _worker(args):
  load, key, only = args
  return score(load(key), key, **only)


def run(load, keys, out, workers=6, **only):
  """Score the snapshots `keys` into the new directory `out`. `only` has the
  rules, fits and designs of `score`, if not all. Prints each snapshot when it
  is done, and at the end why fits failed and which rules did not converge."""
  out = Path(out)
  out.mkdir(parents=True)
  tables = [], [], [], []
  failed, missing = Counter(), Counter()
  with ProcessPoolExecutor(workers) as pool:
    jobs = pool.map(_worker, [(load, key, only) for key in keys])
    for i, (key, parts) in enumerate(zip(keys, jobs), 1):
      for table, rows in zip(tables, parts):
        table.append(pd.DataFrame(rows))
      errors, _, fits, _ = parts
      # The numbers in a reason change from day to day.
      why = [
        f"{x['fit']}: {re.sub(r'-?[0-9][0-9.e+-]*', '#', x['error'])}"
        for x in fits
        if not x["ok"]
      ]
      failed.update(why)
      missing.update(
        x["rule"] for x in errors if np.isnan([x[c] for c in LEVELS]).any()
      )
      print(
        f"{i}/{len(keys)} {key}: {len(fits)} fits, {len(why)} failed",
        flush=True,
      )
  for name, table in zip(TABLES, tables):
    pd.concat(table, ignore_index=True).to_parquet(
      out / f"{name}.parquet", index=False
    )
  print(f"{failed.total()} of {sum(map(len, tables[2]))} fits failed")
  for x, n in failed.most_common():
    print(f"  {n} {x}")
  print(f"{missing.total()} rows of errors without a price")
  for x, n in missing.most_common():
    print(f"  {n} {x}")
