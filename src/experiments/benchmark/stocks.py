"""The rules between expiries (rules.py) on single stocks, around their
quarterly results.

The snapshots are those of collect/theta_stock.py, taken before an
announcement (window `before`) and at least 15 days after it (`ordinary`). Of
the ten closes before it, `next` and `ends` take the last LAST only.

The options are American. A stock without a dividend has calls that are worth
European ones, so only the calls are used, at all strikes. Their forward comes
from put-call parity near the money, after the value of early exercise is taken
off the puts (`forward`), and their discount from the overnight rate. Calls in
the money have wide spreads, so an error at a low strike counts little. As a
check, the fits FIT-otm get the options out of the money instead, the puts
without their value of early exercise.

`designs` says which expiries are hidden from a fit. The others are fitted, and
every rule prices the quotes of a hidden expiry from its two neighbors with the
three levels of rules_run.py: linear in time, a power of it, and the hidden
expiry's own at-the-money variance, cut to the range of theirs, since time does
not know the size of an event. The design `monthly` stands for a stock without
weekly expiries. The rule EVENT is `strike` after the event is taken out
(`without_event`). The errors are those of rules_run.py.

`run` writes five tables into a new directory: errors (a row per hidden
expiry, region of strikes and rule, with sums over quotes), gaps (a row per
pair of neighbors and fit, with the checks of rules.py), fits (a row per fit,
failed ones included), chains (a row per expiry, with its forward) and local
(a row per hidden expiry of `monthly`, strike and rule, with the local
volatility as in rules_money.local).
`report` makes tables and the claims from them, and with --tex the rows of the
paper's tables (rules_tex.py).

    python -m experiments.benchmark.stocks run [--out DIR] [--workers N]
    python -m experiments.benchmark.stocks report [--out DIR] [--tex DIR]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import chain, pairwise, product
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DATA
from ..collect.theta_stock import (
  HOLIDAYS,
  NY,
  announcements,
  eve,
  last_closes,
  path,
  windows,
)
from . import black, fallback, rules_report, rules_tex
from .models import _train
from .prep import build_market, prepare
from .report import fmt
from .rules import (
  RULES,
  conditions,
  densities,
  violations,
  volatility,
  weight,
)
from .rules_money import BEYOND, local_expiry
from .rules_report import BASE, GAIN, RULE
from .rules_run import (
  MAIN,
  SECOND,
  level_between,
  reason,
  smiles_of,
  totals,
)

# The fits by the options that they get: the calls, or those out of the money.
FITS = {"calls": (MAIN, SECOND), "otm": (MAIN, SECOND)}
EVENT = "strike-event"
MIN_DAYS, MAX_DAYS = 2, 70.1  # 70 days, and an hour if the clocks change
MIN_QUOTES = 6
MIN_MONTHLY = 12  # quotes of an expiry that `monthly` keeps
LAST = 4  # closes before an announcement, `across` takes all of the window
# Put-call parity uses the narrowest band of |log(K / spot)| with this many
# strikes at which both sides are quoted.
BANDS, PAIRS = (0.03, 0.06, 0.12), 4
# The effective federal funds rate in percent, from the days on which it
# changed (FRED, series DFF). It stays within 0.03 of these values.
RATES = pd.Series(
  {
    "2023-05-04": 5.08,
    "2023-07-27": 5.33,
    "2024-09-19": 4.83,
    "2024-11-08": 4.58,
    "2024-12-19": 4.33,
    "2025-09-18": 4.10,
    "2025-10-30": 3.88,
    "2025-12-11": 3.64,
    "2026-09-17": 3.88,
    "2026-12-10": 4.14,
  }
)
TABLES = ("errors", "gaps", "fits", "chains", "local")


def puts(S, K, T, r, sigma, n=300):
  """European puts with the strikes K and volatilities sigma, and what early
  exercise adds to them, on one binomial tree of n steps (Cox, Ross and
  Rubinstein)."""
  K, sigma = (np.asarray(x, float)[:, None] for x in (K, sigma))
  up, D = np.exp(sigma * np.sqrt(T / n)), np.exp(-r * T / n)
  q = (1 / D - 1 / up) / (up - 1 / up)
  X = S * up ** np.arange(-n, n + 1, 2)
  european = american = np.maximum(K - X, 0)
  for _ in range(n):
    X = X[:, :-1] * up
    european, american = (
      D * (q * p[:, 1:] + (1 - q) * p[:, :-1]) for p in (european, american)
    )
    american = np.maximum(american, K - X)
  return european[:, 0], (american - european)[:, 0]


def forward(g, spot, T, r):
  """The forward F of an expiry from the parity C - P = D (F - K), with the
  value of early exercise taken off the puts, and the median of that value in
  half-spreads of the puts. Both are nan with fewer than PAIRS strikes.

  F is a median over the strikes, weighted by 1 / half-spread^2. The tree
  takes the implied volatility of the option out of the money."""
  g = g[(g.cbid > 0) & (g.cask > g.cbid) & (g.pbid > 0) & (g.pask > g.pbid)]
  off = np.abs(np.log(g.strike / spot))
  near = [g[off <= band] for band in BANDS if (off <= band).sum() >= PAIRS]
  if not near:
    return np.nan, np.nan
  K, cbid, cask, pbid, pask = (
    near[0][c].to_numpy() for c in ("strike", "cbid", "cask", "pbid", "pask")
  )
  c, p, D = (cbid + cask) / 2, (pbid + pask) / 2, np.exp(-r * T)

  def median(y):
    o = np.argsort(y)
    w = np.cumsum(1 / ((cask - cbid) ** 2 + (pask - pbid) ** 2)[o])
    return y[o][np.searchsorted(w, w[-1] / 2)]

  F = median(K + (c - p) / D)
  k = np.log(K / F)
  w = black.implied_w(k, np.where(k < 0, p, c) / (D * F))
  early = puts(D * F, K, T, r, np.sqrt(w / T))[1]
  F = median(K + (c - p + early) / D)
  return F, np.median(early / ((pask - pbid) / 2))


def prepared(df, options="calls"):
  """The calls of a snapshot, prepared with prices in units of the discounted
  forward, and a row per expiry with its forward. With the options `otm`, puts
  replace the calls below the closing price, without the value of their early
  exercise.

  A quote whose mid has a volatility but neither its bid nor its ask is left
  out, and `dropped` counts them: such a call far in the money bounds nothing,
  and the fits refuse a chain that has one."""
  day = df.snapshot_utc.iloc[0].tz_convert(NY).date()
  r = RATES.loc[: str(day)].iloc[-1] / 100 * 365 / 360  # continuous
  # Without a spot, prep takes the call at every strike.
  mk = df if options == "otm" else df.assign(spot=np.nan)
  mk = build_market(mk, MIN_DAYS, MAX_DAYS / 365)
  spot, g, x = df.spot.iloc[0], mk.groups, mk.expiries
  found = [forward(g[g.e == e], spot, T, r) for e, T in x["T"].items()]
  F, early = np.array(found).reshape(-1, 2).T
  unit = F * np.exp(-r * x["T"].to_numpy())
  x = x.assign(spot=spot, future=F, carry=np.log(unit / spot), early=early)
  scale = unit[g.e]
  g = g.assign(**{c: g[c] / scale for c in ("bid", "ask", "tick")})
  g = g[np.isfinite(scale)]
  extra = pd.Series(0.0, g.index)
  for e, p in g[g.side == "P"].groupby("e"):
    T = x["T"][e]
    w = black.implied_w(np.log(p.strike / F[e]), (p.bid + p.ask) / 2)
    extra[p.index] = puts(unit[e], p.strike, T, r, np.sqrt(w / T))[1] / unit[e]
  g = g.assign(bid=g.bid - extra, ask=g.ask - extra)
  g = g[g.bid > 0]
  if g.empty:
    raise ValueError("No expiry with a forward")
  mk = replace(mk, forward_units=True, expiries=x, groups=g)
  prep = prepare(mk, np.ones(len(g), bool))
  t = prep.t
  loose = t.mid_iv.notna() & t.iv_bid.isna() & t.iv_ask.isna()
  x = x.assign(dropped=loose.groupby(t.e).sum().reindex(x.index, fill_value=0))
  keep = ~loose.to_numpy()
  mk = replace(mk, groups=g[keep])
  return replace(prep, market=mk, train=prep.train[keep], t=t[keep]), x


def standard(days):
  """Whether each day is a standard monthly expiry: the third Friday of its
  month, or the business day before it if that is a holiday."""
  days = np.asarray(days, "datetime64[D]")
  first = days.astype("datetime64[M]").astype("datetime64[D]")
  third = np.busday_offset(first, 2, "forward", weekmask="Fri")
  return days == np.busday_offset(third, 0, "backward", holidays=HOLIDAYS)


def designs(n, first=0, monthly=None, enough=None):
  """The designs on n expiries of which the first `first` come before the
  announcement: {name: (kept, hidden)}, as positions.

  - next: of the expiries after it, the second one is hidden;
  - ends: of those, only the first and the last one are kept;
  - across: the last one before it and the last one of all are kept, and those
    after it are hidden;
  - monthly: of those after it, the `monthly` ones with `enough` quotes are
    kept if there are two or more, and all others between two of them are
    hidden. A monthly one with fewer quotes is neither. Both are arrays of n
    truth values."""
  after, out = np.arange(first, n), {}
  if len(after) > 2:
    out["next"] = np.delete(after, 1), after[1:2]
    out["ends"] = after[[0, -1]], after[1:-1]
  if first and len(after) > 1:
    out["across"] = np.array([first - 1, n - 1]), after[:-1]
  if monthly is not None:
    kept = after[(monthly & enough)[first:]]
    weekly = after[~monthly[first:]]
    if len(kept) > 1:
      weekly = weekly[(weekly > kept[0]) & (weekly < kept[-1])]
      if len(weekly):
        out["monthly"] = kept, weekly
  return out


def chosen(x):
  """`designs` on the expiries of a close that are used, from its rows x of the
  table chains."""
  x = x[x.use]
  enough = x.quotes >= MIN_MONTHLY
  return designs(
    len(x), int(x.before.sum()), x.monthly.to_numpy(), enough.to_numpy()
  )


def without_event(lo, hi, growth, level, k):
  """Fixed strike between a smile lo before an event and a smile hi after it,
  at a date after it with the at-the-money variance `level`.

  Without the event, the at-the-money variance would grow linearly in time, by
  the factor `growth` from lo to hi. What hi has beyond that is the
  event's. It is taken out of hi, and added back to the average. It is at least
  0 and at most what the level has beyond lo. Between two dates after the
  event, this rule would be `strike`."""
  w0, w1 = lo.atm**2, hi.atm**2
  jump = np.clip(w1 - growth * w0, 0, level - w0)
  s = weight(w0, w1 - jump, level - jump, 0.0)
  v0, v1 = volatility(lo, k), volatility(hi, k)
  w = (1 - s) * v0**2 + s * (v1**2 - jump)
  return black.otm(k, w + jump)


def score_expiry(prep, e, lo, hi, T, event):
  """Error sums of every rule and region at the hidden expiry e, between the
  smiles lo and hi, in the columns of rules_run.score_expiry. T has the times of
  lo, e and hi, and `event` says whether the announcement
  lies between lo and e."""
  t = prep.t
  idx = np.flatnonzero((t.e == e) & np.isfinite(t.mid_iv))
  k = t.k.to_numpy()[idx]
  w0, w1 = lo.atm**2, hi.atm**2
  own = prep.sigma_star[e] ** 2 * T[1]
  linear, power = level_between(w0, w1, T[[0, 2]], T[1])
  u = (T[1] - T[0]) / (T[2] - T[0])

  def price(rule, level):
    if rule == EVENT:
      return without_event(lo, hi, T[2] / T[0], level, k)
    try:
      return RULES[rule](lo, hi, u, level, k)
    except ArithmeticError:  # it does not converge
      return np.full(k.shape, np.nan)

  rules = [*RULES, *[EVENT] * event]
  levels = linear, power, min(max(own, w0), w1)
  o = np.array([[price(r, level) for r in rules] for level in levels])
  at = dict(level=linear, power_level=power, own_level=own)
  at["cut"] = not w0 <= own <= w1
  return [row | at for row in totals(prep, e, idx, rules, o)]


def local(prep, e, kept, hidden, smiles, fit):
  """The rows of rules_money.local_expiry at the `hidden` ones beyond two weeks
  of the expiries e, all after the announcement, between the `smiles` that `fit`
  gives on the `kept` ones. The full chain is the same fit on all e."""
  t = _train(prep)
  q = t[t.e.isin(e)]
  try:
    full = smiles_of(fit, q)
  except (ValueError, ArithmeticError) as error:
    print(f"No local volatility: {reason(error)}", flush=True)
    return []
  rows = []
  for h in hidden:
    if prep.T[e[h]] > BEYOND:
      i = int(np.searchsorted(kept, h))
      ends = kept[i - 1 : i + 1]
      new = local_expiry(full, prep.T[e], h, ends, smiles[i - 1 : i + 1])
      T = dict(zip(("T0", "T", "T1"), prep.T[e[[ends[0], h, ends[1]]]]))
      rows += [T | row for row in new]
  return rows


def score(df, a, window):
  """The rows of the TABLES of the snapshot df, in a window of the
  announcement a."""
  parts = [score_options(df, a, window, options) for options in FITS]
  return [[*chain(*tables)] for tables in zip(*parts)]


def chains(df, a, window, options):
  """What a close gives on one set of options: the prepared snapshot, its
  quotes, the rows x of the table chains, the columns that name the close, and
  the designs, as positions in the expiries that are used."""
  prep, x = prepared(df, options)
  close = df.snapshot_utc.iloc[0]
  t = _train(prep)
  day = x.expiry_utc.dt.tz_convert(NY).dt.date.to_numpy("datetime64[D]")
  quotes = t.groupby("e").size().reindex(x.index, fill_value=0)
  # An expiry on the day of the next announcement may come after it.
  use = (quotes >= MIN_QUOTES) & (day < np.datetime64(a["next"]))
  before = (day <= eve(a["day"], a["session"])) & (window == "before")
  head = dict(
    symbol=a["symbol"],
    announcement=f"{a['symbol']} {a['day']}",
    window=window,
    day=f"{close:%Y%m%d}",
  )
  first = last_closes(a["day"], a["session"], LAST)[0]
  last = window == "ordinary" or np.datetime64(f"{close:%Y-%m-%d}") >= first
  x = x.assign(
    expiry=day.astype(str),
    options=options,
    quotes=quotes,
    use=use,
    before=before,
    monthly=standard(day),
    last=last,
  )
  x, found = x.drop(columns="expiry_utc"), chosen(x)
  if not last:
    found = {name: y for name, y in found.items() if name == "across"}
  return prep, t, x, head, found


def score_options(df, a, window, options):
  """`score` for the fits on one set of options."""
  prep, t, x, head, found = chains(df, a, window, options)
  used, before = x.use.to_numpy(), x.before.to_numpy()
  rows = [dict(head, **row) for row in x.to_dict("records")]
  e = np.flatnonzero(used)
  errors, gaps, fits, volatilities = [], [], [], []
  suffix = "" if options == "calls" else f"-{options}"
  for (design, (kept, hidden)), fit in product(found.items(), FITS[options]):
    at = dict(head, design=design, fit=fit + suffix)
    row = dict(at, ok=False, error="")
    fits.append(row)
    q = t[t.e.isin(e[kept])]
    try:  # a ValueError if the solver stops without a solution
      s = smiles_of(fit, q)
    except (ValueError, ArithmeticError) as error:
      row["error"] = reason(error)
      continue
    new, pairs = [], []
    try:
      for j in hidden:
        i = int(np.searchsorted(kept, j))
        near = e[[kept[i - 1], j, kept[i]]]
        T = prep.T[near]
        sums = score_expiry(prep, e[j], s[i - 1], s[i], T, design == "across")
        T = dict(zip(("T0", "T", "T1"), T))
        new += [dict(at, **T, **row) for row in sums]
      for (lo, l), (hi, h) in pairwise(zip(s, e[kept])):
        seen = conditions(lo, hi) | violations(lo, hi) | densities(lo, hi)
        pairs.append(dict(at, T0=prep.T[l], T1=prep.T[h], **seen))
    except ArithmeticError as error:  # a check that does not converge
      row["error"] = reason(error)
      continue
    row["ok"] = True
    errors += new
    gaps += pairs
    if (design, options) == ("monthly", "calls"):
      n = int(before[used].sum())
      new = local(prep, e[n:], kept - n, hidden - n, s, fit)
      volatilities += [dict(at, **row) for row in new]
  return errors, gaps, fits, rows, volatilities


def _worker(job):
  key, a, window = job
  try:
    return score(pd.read_parquet(DATA / key), a, window)
  except ValueError as error:  # no usable chain
    print(f"{key}: {error}", flush=True)
    return [[] for _ in TABLES]


def jobs():
  """The snapshots of all announcements in the period of the paper, with the
  announcement and the window. The closes are in the period, too."""
  from .__main__ import in_period

  every = (
    (str(path(DATA, a["symbol"], day).relative_to(DATA)), a, window)
    for a in announcements().to_dict("records")
    if in_period(a["day"].replace("-", ""))
    for window, days in windows(a["day"], a["session"]).items()
    for day in days
    if in_period(f"{day:%Y%m%d}")
  )
  return [job for job in every if (DATA / job[0]).exists()]


def run(out, workers=6, limit=None):
  """Score the snapshots of all announcements into the new directory `out`."""
  from .__main__ import check_manifest

  found = jobs()[:limit]
  print(f"{len(found)} snapshots -> {out}", flush=True)
  check_manifest([key for key, *_ in found])
  out = Path(out)
  out.mkdir(parents=True)
  tables = [[] for _ in TABLES]
  with ProcessPoolExecutor(workers) as pool:
    for i, parts in enumerate(pool.map(_worker, found), 1):
      for table, rows in zip(tables, parts):
        table += rows
      if i % 50 == 0:
        print(f"{i}/{len(found)}", flush=True)
  for name, table in zip(TABLES, tables):
    pd.DataFrame(table).to_parquet(out / f"{name}.parquet", index=False)
  failed = [x for x in tables[2] if not x["ok"]]
  print(f"{len(failed)} of {len(tables[2])} fits failed")


def daily(x, value="own"):
  """Mean error over the hidden quotes of a snapshot: rows are the snapshots,
  by announcement, columns the rules. A snapshot with an error that is missing
  has none."""
  n = "n_vol" if value.startswith("vol_") else "n"
  g = x.groupby(["announcement", "day", "rule"])[[value, n]].sum(skipna=False)
  return (g[value] / g[n]).unstack("rule")


def compare(x, base=BASE, value="own", against=None, block=rules_report.WEEKS):
  """RULE against the rule `base` on the rows x, both with the errors `value`,
  or the second one with the errors `against`: means over the snapshots that
  both price, and intervals that resample blocks of `block` whole weeks of
  announcements, since many companies report in the same week. `better` counts
  the announcements on which RULE has the smaller error."""
  both = (RULE, value), (base, against or value)
  d = pd.concat([daily(x[x.rule == r], c) for r, c in both], axis=1).dropna()
  if d.empty:  # the rest is nan, and no claim passes
    return dict(snapshots=0, announcements=0, better=0)
  a, b = d[RULE].to_numpy(), d[base].to_numpy()
  name = d.index.get_level_values("announcement")  # it ends with the day
  week = rules_report.blocks(name.str[-10:].str.replace("-", ""), block)
  each = d.groupby(name).mean()
  return dict(
    {RULE: a.mean(), "base": b.mean()},
    **rules_report.bootstrap(a, b, week),
    snapshots=len(d),
    weeks=len(set(week)),
    announcements=len(each),
    better=int((each[RULE] < each[base]).sum()),
  )


def by(x, columns, **what):
  """`compare` for the rows of x at each level of the columns."""
  g = x.groupby(columns, sort=False)
  parts = {key: compare(y, **what) for key, y in g}
  return pd.DataFrame(parts).T.rename_axis(columns)


def claims(x):
  """The four claims, by fit: before announcements and on ordinary days, with
  `next` and `ends`, RULE is GAIN better than BASE."""
  x, at = x[x.design.isin(["next", "ends"])], ["fit", "window", "design"]
  c = by(x, at, block=rules_report.CLAIM_WEEKS)
  return c.assign(passed=(c.change <= -GAIN) & (c.hi95 < 0))


def levels(x, unit=""):
  """`compare` with BASE, both with the same level, for each of the three, and
  RULE with the power of time against BASE with the linear level
  (`usual`), as in rules_report.levels, by fit, window and design."""
  pairs = {level: (c, c) for level, c in rules_report.LEVELS.items()}
  pairs["usual"] = "power", "err"
  at = ["fit", "window", "design"]
  parts = {
    level: by(x, at, value=unit + a, against=unit + b)
    for level, (a, b) in pairs.items()
  }
  return pd.concat(parts, names=["level"])


def others(x, value="own"):
  """`compare` with every other rule, by fit, window and design."""
  at = ["fit", "window", "design"]
  parts = {
    (*key, rule): compare(y, rule, value)
    for key, y in x.groupby(at, sort=False)
    for rule in y.rule.unique()
    if rule != RULE
  }
  return pd.DataFrame(parts).T.rename_axis([*at, "against"])


def coverage(x, fits):
  """What is behind each design: names, announcements, snapshots, hidden
  expiries and quotes, the share of these expiries whose own variance is cut,
  and the fits that failed."""
  at = ["fit", "window", "design"]
  one = x[x.rule == RULE]
  snapshots = one.drop_duplicates([*at, "announcement", "day"]).groupby(at)
  expiries = one.drop_duplicates([*at, "announcement", "day", "T"]).groupby(at)
  return pd.DataFrame(
    dict(
      names=snapshots.symbol.nunique(),
      announcements=snapshots.announcement.nunique(),
      snapshots=snapshots.size(),
      expiries=expiries.size(),
      quotes=one.groupby(at).n.sum(),
      cut=expiries.cut.mean(),
      failed=(~fits.ok).groupby([fits[c] for c in at]).sum(),
    )
  )


def left_out(c):
  """The closes of the design `monthly`, from the table chains, by options and
  window: all, those with fewer than two monthly expiries that can be kept,
  those with no other expiry between two of them, and the rest."""

  def one(x):
    found = chosen(x)
    after = x[x.use & ~x.before & x.monthly & (x.quotes >= MIN_MONTHLY)]
    return pd.Series(
      dict(
        closes=1,
        few=int(len(after) < 2),
        nothing_between=int(len(after) > 1 and "monthly" not in found),
        scored=int("monthly" in found),
      )
    )

  at = ["options", "window"]
  each = c[c["last"]].groupby([*at, "announcement", "day"])
  return each.apply(one).groupby(at).sum()


def report(out, tex=None):
  """The tables of a run, as CSV files and in STOCKS.md, next to its own, and
  the rows of the paper's tables in the directory tex."""
  out = Path(out)
  x, g, f, c = (pd.read_parquet(out / f"{name}.parquet") for name in TABLES[:4])
  g = rules_report.finer(g, out.parent / "rules-log-stocks.parquet")
  main, at = x[x.fit == MAIN], ["window", "design"]
  negative = {
    fit: rules_report.densities(pairs) for fit, pairs in g.groupby("fit")
  }
  inside = by(main, at, value="in_own")  # where more is better
  forwards = c[c.use & (c.options == "calls")]
  forwards = forwards.assign(gap=100 * c.carry.abs())[["early", "gap"]]
  pairs = {"all": g, **dict(iter(g.groupby("fit")))}
  distinct = {fit: rules_report.distinct(p) for fit, p in pairs.items()}
  tables = {
    "claims": ("The claims", claims(x)),
    "rules": (f"{RULE} against every other rule", others(x)),
    "points": ("In points of volatility", by(main, at, value="vol_own")),
    "inside": (
      "Share of the quotes inside the spread",
      inside[[RULE, "base", "diff", "lo95", "hi95"]],
    ),
    "regions": ("By region of strikes", by(x, ["fit", *at, "region"])),
    "names": ("By name", by(main, [*at, "symbol"])),
    "coverage": ("Behind each design", coverage(x, f)),
    "failed": ("Failed fits", f[~f.ok].set_index("announcement")),
    "gaps": (
      "Conditions of the theorem and arbitrage",
      rules_report.checks(g),
    ),
    "reach": ("Largest V^2 - k V V'", rules_report.reach(g)),
    "densities": (
      "Pairs with a negative density at some weight",
      pd.concat(negative, names=["fit", "rule"]),
    ),
    "distinct": (
      "Distinct pairs of expiries with a violation",
      pd.concat(distinct, names=["fit"]),
    ),
    "surfaces": (
      "Share of the closes with a violation",
      rules_report.surfaces(g, ("fit", "window", "design")),
    ),
    "forwards": (
      "Forwards: early exercise of the puts near the money in half-spreads, "
      "and the discounted forward against the closing price, in percent",
      forwards.describe(percentiles=[0.05, 0.5, 0.95]),
    ),
  }
  if "monthly" in c:
    tables["monthly"] = "Closes of the design `monthly`", left_out(c)
  if "power" in x:  # the run has the levels that time gives
    tables |= {
      "levels": ("With each level at the money", levels(x)),
      "levels_mid": (
        "The same, distance to the mid in half-spreads",
        levels(main, "mid_"),
      ),
      "rules_linear": (
        f"{RULE} against every other rule, the level linear in time",
        others(x, "err"),
      ),
      "rules_power": (
        f"{RULE} against every other rule, the level a power of time",
        others(x, "power"),
      ),
      "rules_mid": (
        "The same, distance to the mid in half-spreads",
        others(main, "mid_power"),
      ),
    }
    if f"growth_{fallback.TEST}" in g:
      each = {
        level: fallback.scores(x, g, ["fit", *at], compare, c)
        for level, c in rules_report.LEVELS.items()
      }
      tables |= {
        "tested": (
          "White's rule with a test",
          pd.concat(each, names=["level"]),
        ),
        "tested_days": (
          "How often it fails, and changes overnight",
          fallback.days(g, ["fit", *at]),
        ),
      }
  if (out / "local.parquet").exists():
    v = rules_report.sizes(pd.read_parquet(out / "local.parquet"))
    tables |= {
      "local": ("Error of the local volatility, in points", levels(v)),
      "local_rules": (
        f"The same, {RULE} against every other rule, the level "
        f"{rules_report.NAMES[rules_report.LEVEL]}",
        others(v, rules_report.VALUE),
      ),
    }
  md = [
    "# Rules between expiries on single stocks\n",
    "Errors: distance outside the spread in half-spreads, mean over the "
    "hidden quotes of a snapshot, then over snapshots, with the hidden "
    f"expiry's own at-the-money variance. diff and change: {RULE} against the "
    f"rule in the column base, {BASE} if no other is named, with 95% intervals "
    f"over resamples of blocks of {rules_report.WEEKS} weeks of announcements, "
    "and of single weeks for the claims.\n",
  ]
  for name, (title, table) in tables.items():
    table.to_csv(out / f"{name}.csv")
    md += [f"## {title}\n", fmt(table), "\n"]
  (out / "STOCKS.md").write_text("\n".join(md))
  print(fmt(tables["claims"][1]))
  print(f"wrote {out}")
  if tex:
    close = ["symbol", "day"]
    used = c[c.use & (c.options == "calls")]
    used = used.merge(main[close].drop_duplicates()).groupby(close).size()
    level = tables["levels"][1] if "levels" in tables else None
    tested = [tables[k][1] for k in ("tested", "tested_days") if k in tables]
    rules_tex.write_stocks(tables["rules"][1], used, tex, level, tested)
    print(f"wrote {tex}")


def main(argv=None):
  ap = argparse.ArgumentParser(
    prog="python -m experiments.benchmark.stocks",
    description="Rules between expiries on single stocks.",
  )
  ap.add_argument("cmd", choices=("run", "report"))
  ap.add_argument("--out", default=DATA / "results" / "stocks")
  ap.add_argument("--tex", help="directory for the rows of the paper's tables")
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--limit", type=int)
  a = ap.parse_args(argv)
  if a.cmd == "run":
    run(a.out, a.workers, a.limit)
  else:
    report(a.out, a.tex)


if __name__ == "__main__":
  main()
