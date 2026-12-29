"""The smiles of the runs once more: points 13 to 15 of the additions to
docs/paper/protocol.md, which need more of them than a run stores.

`run` fits every chain again as rules_run.py and stocks.py do, in the main
clock of the data set, and writes a row for each pair of neighboring smiles
into RESULTS/rules-log-DATASET.parquet:

- `log`, the `condition` for averages of log V along rays, and `reach` and `ok`
  of rules.conditions, that for averages of V;
- `slowest`, where the total variance of the rule `white` grows least between
  quoted strikes, and why, among the places at which the two smiles have no
  arbitrage of their own (`clean`);
- `falls`, by how much it falls, and `forced`, whether the quotes alone say so;
- the number of quotes of both, `n0` and `n1`.

`report` writes the shares of the pairs that satisfy each condition, the sizes
of the falls, and the counts of the pairs of single stocks on which `white`
fails, into RESULTS/rules-log, and with --tex the rows of the paper's tables.
If RESULTS has the run of a data set too, both must have the same pairs with
the same `reach` (`agree`).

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
from .rules import conditions, in_order, strike_at
from .rules_report import SIZES, cycles
from .rules_run import MAIN, SECOND, chains, clocks, smiles_of

FITS = (MAIN, SECOND)
FAR = np.geomspace(1, 60, 500)  # beyond the last knot, in multiples of it
CONVEX = 1e-6  # half of (V^2)'' may be this far below 0: the solver of CVI
# The columns of `falls` and `forced`.
SIZED = ("fall_any", "fall_any_z", "fall", "fall_z", "half", "forced")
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
  """The condition for averages of log V along rays, over the rays of both
  grids. On a ray y = k / V let v(y) be the V of a smile, t = v'/v and
  h = 1 - k V'/V = 1 / (1 + y t). The ray satisfies (C) if V^2 <= bound(h) for
  both smiles, and (W) if V rises away from the money in both, both V^2 are
  convex in k, and (v t)^2 / 4 + max(t0^2, t1^2) <= 1 for every weight.

  Returns the largest left side over its bound, of (C) or of (W), whichever is
  smaller on a ray. The condition holds if it is at most 1."""
  y = np.concatenate([(k := grid(q)) / q.jet(k)[0] for q in (lo, hi)])
  y = np.unique(y)
  side = np.where(y < 0, -1.0, 1.0)
  v, t, bell, wings = [], [], np.zeros(len(y)), np.ones(len(y), bool)
  for q in (lo, hi):
    a, p, c = q.jet(strike_at(q.jet, y, y * q.atm))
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


def clean(lo, hi, strikes):
  """Whether a rule that reads lo at the first and hi at the second of the
  `strikes` finds no arbitrage of the smiles there: no negative density, and hi
  not below lo at either of the two (rules.densities)."""
  k0, k1 = strikes
  free = (g_of(lo, k0) >= 0) & (g_of(hi, k1) >= 0)
  return free & in_order(lo, hi, strikes)


def growth(x, lo, hi):
  """The two parts of d log V^2 / d log t of the rule `white` at a fixed
  strike, for each x = k / sqrt(t): the growth of V^2 from lo to hi at equal x
  in log t, and -x/2 d log V^2 / dx, a row for each of the weights s = 0 and
  s = 1, in between which it is affine."""
  root = [np.sqrt(q.time) for q in (lo, hi)]
  (v0, p0, _), (v1, p1, _) = (q.jet(x * r) for q, r in zip((lo, hi), root))
  rise = 2 * np.log(v1 / v0) / np.log(hi.time / lo.time)
  return rise, np.array([-x * root[0] * p0 / v0, -x * root[1] * p1 / v1])


def slowest(lo, hi):
  """Where d log V^2 / d log t of the rule `white` is least at a fixed strike,
  over all weights s and the x = k / sqrt(t) at which both strikes are quoted
  and `clean`.
  It is the sum of `rise` and `slide`, the two parts of `growth`. `z` is
  k / V(0) of lo at this x, and `theta` the `rise` at the money. `growth_any`
  is the least one at any strike. Both are inf without such an x."""
  root = [np.sqrt(q.time) for q in (lo, hi)]
  x = np.concatenate([grid(q) / r for q, r in zip((lo, hi), root)])

  def total(x):
    """The growth where the smiles are clean, and inf elsewhere."""
    use = clean(lo, hi, [x * r for r in root])
    return np.where(use, np.add(*growth(x, lo, hi)), np.inf)

  out = dict(
    theta=2 * np.log(hi.atm / lo.atm) / np.log(hi.time / lo.time),
    growth_any=total(x).min(),
  )
  first, last = np.array([q.quoted / r for q, r in zip((lo, hi), root)]).T
  first, last = first.max(), last.min()
  if first > last:
    return out | dict(growth=np.inf)
  x = np.r_[x[(x > first) & (x < last)], np.linspace(first, last, 801)]
  each, (rise, slides) = total(x), growth(x, lo, hi)
  j, i = np.unravel_index(each.argmin(), each.shape)
  if not np.isfinite(each[j, i]):
    return out | dict(growth=np.inf)
  return out | dict(
    growth=rise[i] + slides[j, i],
    rise=rise[i],
    slide=slides[j, i],
    s=float(j),
    z=x[i] * root[0] / lo.atm,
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


def falls(lo, hi, T, quotes):
  """The largest fall of the total variance of `white` between two dates of the
  gap at a fixed strike, in points of volatility at the later date:
  (V(t, k) - V(t', k)) / sqrt(t') for t < t', where the smiles are `clean` at
  all dates from t to t'. `fall_any` is over all strikes and
  `fall` over those at which both expiries are read between their quotes, at
  both dates, nan if there are none. `fall_any_z` and `fall_z` are their strikes
  over the V(0) of the rule at the later date, and `half` is half the distance
  between the rule with both smiles at the ask and at the bid, where `fall`
  is."""
  times = lo.time, hi.time
  rule = Rule(times, T, *(lambda k, q=q: q.jet(k)[0] for q in (lo, hi)))
  s, out = np.linspace(0, 1, 65)[:, None], {}
  ends = [k * f for q in (lo, hi) for k in q.quoted for f in (0.5, 1, 2)]
  k = np.r_[grid(lo), grid(hi), np.linspace(min(ends), max(ends), 1601)]
  v, strikes = rule(s, k), rule.strikes(s, k)
  free = clean(lo, hi, strikes)
  inside = [
    (q.quoted[0] <= x) & (x <= q.quoted[1]) for q, x in zip((lo, hi), strikes)
  ]
  for name, use in (
    ("fall_any", free),
    ("fall", free & inside[0] & inside[1]),
  ):
    drop, top = np.full(v.shape, -np.inf), np.full(len(k), -np.inf)
    for i, here in enumerate(use):
      top = np.where(here, np.maximum(top, v[i]), -np.inf)
      drop[i, here] = (top - v[i])[here]
    drop /= rule.root(s)
    i, j = np.unravel_index(drop.argmax(), drop.shape)
    if np.isfinite(drop[i, j]):
      z = k[j] / rule(s[i], np.zeros(1))
      out |= {name: 100 * drop[i, j], f"{name}_z": z[0]}
      if name == "fall":
        ask, bid = (
          Rule(times, T, *(lines(q, x, side) for q, x in zip(quotes, T)))
          for side in ("iv_ask", "iv_bid")
        )
        spread = ask(s[i], k[j : j + 1]) - bid(s[i], k[j : j + 1])
        out["half"] = 50 * (spread / rule.root(s[i]))[0]
  return out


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
  where `white` fails at any strike."""
  rows = []
  for i, (lo, hi) in enumerate(pairwise(smiles)):
    ends, two = T[i : i + 2], quotes[i : i + 2]
    row = dict(T0=ends[0], T1=ends[1], n0=len(two[0]), n1=len(two[1]))
    row |= dict(log=condition(lo, hi)) | slowest(lo, hi)
    seen = conditions(lo, hi)
    row |= {name: seen[name] for name in ("reach", "ok")}
    row |= dict.fromkeys(SIZED, np.nan)
    if row["growth_any"] < -SIZES[0]:
      two = [q[(q.iv_bid > 0) & (q.iv_ask > 0)].sort_values("k") for q in two]
      if min(map(len, two)) > 1:
        row |= falls(lo, hi, ends, two)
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
  each = g.assign(rays=g.ok, log=g.log <= 1).groupby(by, observed=True)
  return each[["rays", "log"]].mean().assign(pairs=each.size())


def fall_sizes(g, by):
  """By level of the columns `by` of the pairs g: how many there are and on how
  many the total variance of `white` falls, at any strike (`any`) and between
  quoted strikes (`inner`); the median and the largest of the falls of these
  pairs, in points of volatility; for those between quoted strikes also the
  median of half the spread there (`half`) and the share of the falls that are
  larger (`above`), both over the pairs that have a spread there; the pairs
  with quotes at strikes that allow the question of `forced` (`asked`), and
  those on which the quotes force a fall."""
  low = -SIZES[0]
  g = g.assign(
    any=g.growth_any < low, inner=g.growth < low, above=g.fall > g.half
  )
  each = g.groupby(by, observed=True)
  out = each[["any", "inner"]].sum().assign(pairs=each.size())
  for name, value in (("any", "fall_any"), ("inner", "fall")):
    size = g[g[name]].groupby(by, observed=True)[value]
    out[f"{name}_median"], out[f"{name}_max"] = size.median(), size.max()
  inner = g[g.inner & g.half.notna()].groupby(by, observed=True)
  out = out.join(inner[["half"]].median()).join(inner[["above"]].mean())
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
  """Stop unless the pairs g are those of the run that stored the checks `old`.
  The solver behind both fits stops at an accuracy, so the smiles depend a
  little on the machine: returns the largest relative difference of `reach`."""
  at = [c for c in ("snapshot", "symbol", "announcement", "window") if c in g]
  at += ["day", "clock", "design", "fit", "T0", "T1"]
  old = old[old.fit.isin(g.fit.unique()) & old.clock.isin(g.clock.unique())]
  both = g[[*at, "reach"]].merge(
    old[[*at, "reach"]], on=at, how="outer", suffixes=("", "_old")
  )
  off = (both.reach / both.reach_old - 1).abs()
  if off.isna().any():
    n = f"{off.isna().sum()} of {len(both)}"
    raise ValueError(f"{n} pairs differ from those of the run")
  return off.max()


def report(out, tex=None):
  """The tables of the files that `run` has written into the directory out."""
  out, tables = Path(out), {}
  found = sorted(out.glob("rules-log-*.parquet"))
  data = {f.stem.removeprefix("rules-log-"): pd.read_parquet(f) for f in found}
  for ds, g in data.items():
    folder = out / ("stocks" if ds == "stocks" else f"rules-{ds}")
    if (folder / "gaps.parquet").exists():
      old = pd.read_parquet(folder / "gaps.parquet")
      off = agree(g, old)
      print(f"{ds}: the {len(g)} pairs of the run, within {off:.1%}")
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
