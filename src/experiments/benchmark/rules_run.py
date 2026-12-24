"""Score the rules between expiries (rules.py) at expiries hidden from a fit.

For each snapshot, clock, design (splits.between) and fit: fit the kept
expiries, then price the quotes of every held-out expiry from the fitted
smiles of its two neighbors, under every rule and three times: with the
at-the-money total variance linear in the clock (err), a power of the clock
(power), and that of the held-out expiry itself, cut to the range of its
neighbors (own), which leaves the error in the shape of the smile only. The
error of a quote is its distance outside the spread, in half-spreads, the
half-spread at least half a tick.

A held-out expiry keeps its own forward and discount, as if they were quoted:
the rules interpolate volatility, not forwards. `library` is the surface that
smileforge publishes, its blend of calls with four slices inserted in each
gap; the other rules use the fitted expiries only.

SPX and the coins run on two clocks: first trading time, in which closed days
count nothing for SPX and weekends count less for the coins, then calendar
time, for the design one-out with LSCW only. Other markets run on calendar
time. The design `all` fits every expiry and holds out
none; it gives V and its first two derivatives at the money. Every gap
between kept expiries, of every fit, is checked for the theorem's conditions
and for arbitrage of the rule `rays` in between (rules.conditions,
rules.violations).

A run writes four tables into a new directory: errors (a row per held-out
expiry, region of strikes and rule, with sums over quotes), gaps (a row per
gap and fit), fits (a row per fit, failed ones included) and smiles (a row
per expiry of the design `all`).
"""

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from smileforge import fit_cvi, fit_lscw

from .models import _train
from .prep import COINS, premium, prepare, trading_time, weekend_time
from .rules import RULES, Smile, conditions, violations, weight
from .splits import between

FITS = {
  "lscw": (fit_lscw, ["mid_iv", "err"]),
  "cvi": (fit_cvi, ["mid_iv", "iv_bid", "iv_ask"]),
}
MIN_QUOTES = 12  # an expiry with fewer is left out of the snapshot
REGIONS = ("core", "shoulder", "wing")  # |z| <= 1, <= 2.5 and beyond
TABLES = ("errors", "gaps", "fits", "smiles")


def clocks(market):
  """Time to each expiry under each clock, the main one first."""
  calendar = market.expiries["T"].to_numpy()
  if market.underlying == "SPX":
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


def distance(prep, idx, o):
  """Distance of the normalized prices o outside the spreads of the target
  rows idx, in half-spreads."""
  t, p = prep.t.iloc[idx], premium(prep, idx, o)
  bid, ask, tick = (t[c].to_numpy() for c in ("bid", "ask", "tick"))
  out = np.maximum.reduce([bid - p, np.zeros(len(p)), p - ask])
  return out / np.maximum((ask - bid) / 2, tick / 2)


def score_expiry(prep, e, lo, hi, times, tau, surface):
  """Error sums of every rule and region at the held-out expiry e, at clock
  time tau, between the fitted smiles lo and hi of the clock times `times`."""
  t = prep.t
  idx = np.flatnonzero((t.e == e) & np.isfinite(t.mid_iv))
  k = t.k.to_numpy()[idx]
  w0, w1 = lo.atm**2, hi.atm**2
  u = (tau - times[0]) / (times[1] - times[0])
  own = prep.sigma_star[e] ** 2 * prep.T[e]
  linear, power = level_between(w0, w1, times, tau)
  levels = {"err": linear, "power": power, "own": min(max(own, w0), w1)}
  z = np.abs(k) / np.sqrt(own)
  region = np.where(z <= 1, 0, np.where(z <= 2.5, 1, 2))
  n = np.bincount(region, minlength=len(REGIONS))
  sums = {}
  for name, level in levels.items():
    prices = {r: rule(lo, hi, u, level, k) for r, rule in RULES.items()}
    # The published surface at the time where its variance is that level.
    s = weight(w0, w1, level, u)
    prices["library"] = surface.otm((1 - s) * times[0] + s * times[1], k)
    for r, o in prices.items():
      d = distance(prep, idx, o)
      if not np.isfinite(d).all():
        raise FloatingPointError(f"{r} does not price every quote")
      sums[r, name] = np.bincount(region, d, len(REGIONS))
  return [
    dict(
      region=REGIONS[j],
      rule=r,
      n=int(n[j]),
      err=sums[r, "err"][j],
      power=sums[r, "power"][j],
      own=sums[r, "own"][j],
      level=linear,
      power_level=power,
      own_level=own,
      cut=not w0 <= own <= w1,
    )
    for r in [*RULES, "library"]
    for j in np.flatnonzero(n)
  ]


def score(market, key):
  """The rows of errors, gaps, fits and smiles of one snapshot."""
  prep = prepare(market, np.ones(len(market.groups), bool))
  t = _train(prep)
  count = t.groupby("e").size()
  e = count.index[count >= MIN_QUOTES].to_numpy()
  T = prep.T[e]
  monthly = None
  if market.underlying == "SPX":
    opening = market.expiries.expiry_utc.dt.tz_convert("America/New_York")
    monthly = (opening.dt.hour < 12).to_numpy()[e]
  designs = {"all": (np.arange(len(e)), np.zeros(0, int))}
  designs.update(between(T, monthly))
  head = dict(
    snapshot=key,
    day=f"{market.snapshot:%Y%m%d}",
    underlying=market.underlying,
  )
  errors, gaps, fits, smiles = [], [], [], []
  for c, (clock, time_to) in enumerate(clocks(market).items()):
    tau = time_to[e]
    tied = bool((np.diff(tau) <= 0).any())
    for design, (kept, held) in designs.items():
      for fit, (solve, cols) in FITS.items():
        if c and (design != "one-out" or fit != "lscw"):
          continue
        at = dict(head, clock=clock, design=design, fit=fit)
        row = dict(at, kept=len(kept), held=len(held), ok=False, error="")
        fits.append(row)
        if tied:
          row["error"] = "two expiries at one time"
          continue
        q = t[t.e.isin(e[kept])]
        times = pd.Series(tau, e).loc[q.e].to_numpy()
        scale = np.sqrt(q["T"].to_numpy() / times)[:, None]
        t0 = time.perf_counter()
        try:
          r = solve(np.c_[times, q.k, q[cols].to_numpy() * scale])
          row["ms"] = (time.perf_counter() - t0) * 1e3
          s = [Smile(r.fitted.family, p) for p in r.fitted.parameters]
          new, checks = [], []
          for j in held:
            i = int(np.searchsorted(kept, j))
            ends = kept[i - 1 : i + 1]
            where = dict(at, e=int(e[j]), T=T[j], T0=T[ends[0]], T1=T[ends[1]])
            new += [
              dict(where, **x)
              for x in score_expiry(
                prep, e[j], s[i - 1], s[i], tau[ends], tau[j], r.surface
              )
            ]
          for lo, hi, a, b in zip(s, s[1:], T[kept], T[kept][1:]):
            seen = conditions(lo, hi) | violations(lo, hi)
            checks.append(dict(at, T0=a, T1=b, **seen))
          jets = [q(np.zeros(1), True) for q in s] if design == "all" else []
        except Exception as error:
          row["error"] = f"{type(error).__name__}: {error}"[:200]
          continue
        row.update(ok=True, repairs=r.repairs)
        errors += new
        gaps += checks
        for i, jet in enumerate(jets):
          jet = dict(zip(("atm", "slope", "curve"), np.concatenate(jet)))
          smiles.append(dict(at, e=int(e[i]), T=T[i], tau=tau[i], **jet))
  return errors, gaps, fits, smiles


def _worker(args):
  load, key = args
  return score(load(key), key)


def run(load, keys, out, workers=6):
  """Score the snapshots `keys` into the new directory `out`."""
  out = Path(out)
  out.mkdir(parents=True)
  tables = [], [], [], []
  with ProcessPoolExecutor(workers) as pool:
    jobs = pool.map(_worker, [(load, key) for key in keys])
    for key, parts in zip(keys, jobs):
      for table, rows in zip(tables, parts):
        table.append(pd.DataFrame(rows))
      failed = sum(not f["ok"] for f in parts[2])
      print(f"{key}: {len(parts[2])} fits, {failed} failed", flush=True)
  for name, table in zip(TABLES, tables):
    pd.concat(table, ignore_index=True).to_parquet(
      out / f"{name}.parquet", index=False
    )
