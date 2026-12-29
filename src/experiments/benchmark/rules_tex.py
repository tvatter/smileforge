"""Rows of the paper's tables on the rules between expiries.

`write` turns the tables of rules_report.py into .tex files, so that nobody
types a number of the article or its supplement by hand. A file has the rows
of one table, without a rule above or below, and is left out if the report has
no such table. The smiles are those of the main fit (rules_run.MAIN) unless a
line says otherwise. For each data set:

- data-DATA: days, and expiries of a day before any is hidden, as two cells;
- levels-DATA: equal strike and rays with the level linear in time, a power
  of time and the hidden expiry's own; change along rays at the second level,
  and from the usual rule;
- same-DATA: change along rays at the same level, for the three levels;
- points-DATA: usual rule, equal strike and rays in points of volatility, then
  the share of the quotes inside the spread in percent;
- robust-DATA, regions-DATA: on each of the two sparse chains, the change
  along rays from the usual rule and at the same level. The rows are the other
  choices of rules_report.robust and the regions of strikes;
- monthly-DATA: by region of strikes on the monthly chain, the usual rule,
  equal strike and rays, then the same two changes;
- local-DATA: error of the local volatility of the sparse chains with the
  usual rule, equal strike and rays; change of the last one from the usual
  rule; days on which it is better;
- lines-DATA: distance of V(0)V'(0) from a line in V(0) and in V(0)^2, in
  percent, and the share of days on which the first is closer: within two
  weeks, then beyond;
- maturity-DATA: exponent of the skew, errors of the skew and of the prices, a
  column per class of maturity;
- prices-DATA: errors of the prices only, for every chain;
- white-DATA: beyond two weeks, then within them: White's rule, rays, and the
  change from the first to the second, at the level that is a power of time;
- mid-DATA: distance to the mid beyond two weeks, in half-spreads, under the
  usual rule and, at the level that is a power of time, at equal strike, for
  the shape, for White's rule and along rays; change along rays from the usual
  rule and from equal strike;
- surfaces-DATA: on the chain that hides nothing (the design `all`), the share
  of days in percent on which a rule has a negative density for some pair of
  neighbors, everywhere and between the quoted strikes, each below 0 and below
  -0.001; then the same four for a total variance that falls in time;
- free-DATA: beyond two weeks, the error along rays, then the change along rays
  from each of the other rules that exclude arbitrage (rules_report.FREE), at
  the level that is a power of time;
- tested-DATA: White's rule with a test (fallback.py), beyond two weeks, at the
  level that is a power of time: the errors of White's rule, of rays, and of
  White's rule with rays, then with averages of log V along rays, on the pairs
  that fail; the change of the third from the second and from the first; the
  share of the days in percent with a pair that fails, and on which the rule
  of a pair is not that of the day before. The first row is the chain that
  hides nothing, so it has the last two only;
- money-DATA, money-short-DATA: products of rules_money.py.

For several data sets, if the report has them all:

- claims-1 to claims-4: every line of a round of docs/paper/protocol.md. The
  fourth ends with the change and the outcome from July 2025 on;
- weekends: errors within two weeks for the coins, in calendar time and with
  slower weekends;
- rules: errors of every rule on COLUMNS, then the pairs of neighboring smiles
  of all data in which it gives a negative density, and those inside quotes. A
  comment ends the row of a rule that could not price some hidden expiries;
- rules-cycle: the errors of every rule on the chain `cycle`, a column per
  index, if the report has any;
- violations: for every average, the pairs of neighboring smiles of all data
  with a negative density, the distinct pairs of expiries behind them, and
  those with a g below -0.001 and below -0.01; then the same four where the
  least g is inside the quotes.

`write_stocks` does the same with the comparisons of stocks.py, on STOCKS:

- data-stocks: closes, and expiries of a close before any is hidden;
- stocks: closes; errors at equal strike and along rays and their change, with
  the smiles fitted to calls, then to the options out of the money;
- stocks-rules: errors of every rule with the calls, for both fits;
- stocks-levels: with the calls and the level linear in time, a power of time
  and the hidden expiry's own: equal strike, rays and the change; then the
  change along rays from the usual rule. It has rows for MONTHLY too;
- stocks-tested: the closes and the columns of tested-DATA, over closes. It has
  rows for MONTHLY too;
- stocks-usual: the complete rules, with levels that a clock gives, before
  results next to the ordinary days: closes, the usual rule, rays with the
  power of time, and the change. It has rows for MONTHLY too.

`write_log` does the same with the tables of rules_log.py:

- condition: a row for each data set: the pairs of neighbors on the
  chain that hides nothing, and the share of them in percent that satisfies the
  condition for averages of V along rays, then a column per chain with the share
  that satisfies the one for averages of log V;
- falls, and falls-second with the second fit: for each index the chain that
  hides nothing, `cycle` and the denser of the sparse chains, then the single
  stocks with each pair of expiries once: the pairs of neighbors; those on which
  the total variance of White's rule falls in time, the median and the largest
  fall in points of volatility; the same three between quoted strikes, half the
  spread there, the share of the falls in percent that are larger, and the pairs
  on which the quotes force a fall;
- stocks-growth: the pairs of single stocks by theta, the growth of the total
  variance at the money. Before results, then on ordinary days: the pairs, and
  those on which the total variance of White's rule falls between quoted
  strikes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .rules_report import BASE, FREE, LEVELS, MATURITY, RULE, SINCE
from .rules_run import MAIN, SECOND

# The data sets, with the coins in the order of `weekends`.
NAMES = {
  "spx-2026": "SPX, 2026",
  "spx-test": r"SPX, July--Dec.\ 2025",
  "spx-dev": "SPX, Jan.--June 2025",
  "spx-2023-24": "SPX, 2023--2024",
  "ndx": "Nasdaq-100, 2023--2026",
  "rut": "Russell 2000, 2023--2026",
  "btc-2022-24": "Bitcoin, 2022--2024",
  "eth-2022-24": "Ether, 2022--2024",
  "btc-test": r"Bitcoin, July--Dec.\ 2025",
  "eth-test": r"Ether, July--Dec.\ 2025",
}
# The rounds: the table of their claims and the data.
ROUNDS = {
  "claims": ("spx-2023-24", "eth-test:calendar"),
  "second": ("spx-2026", "btc-test:calendar"),
  "third": ("btc-2022-24", "eth-2022-24"),
  "fourth": ("ndx", "rut"),
}
MARKETS = {
  "spx": "SPX",
  "btc": "bitcoin",
  "eth": "ether",
  "ndx": "Nasdaq-100",
  "rut": "Russell 2000",
}
# What rays are compared with in a claim, if not with the usual rule, and its
# maturities, if not all of them.
AGAINST = {
  "d": "calendar time",
  "2b": "equal strike",
  "3a": "calendar time",
  "3c": "equal strike",
  "4b": "equal strike",
}
SPANS = {
  "beyond 14 days": "beyond 2 weeks",
  "within 14 days": "within 2 weeks",
}
CHAINS = {
  "one-out": "full",
  "monthlies": "monthly",
  "cycle": "cycle",
  "thin-0.4": "factor $2.2$",
  "thin-0.8": "factor $5$",
}
SPARSE = ("thin-0.4", "thin-0.8")
# The rules of most tables: BASE and RULE have the same level.
THREE = {
  "usual": "usual rule",
  BASE: "$V^2$ at equal strike",
  RULE: "$V$ along rays",
}
CASES = {
  "as scored": "As in the other tables, blocks of 4 weeks",
  "one weight per expiry": "One weight for each hidden expiry",
  "single weeks": "Single weeks",
  "blocks of 13 weeks": "Blocks of 13 weeks",
  "second fit": "Smiles of the second fit",
  "no fit": "Smiles without a fit",
  "other clock": "The other clock",
  "since July 2025": "From July 2025 on",
}
REGIONS = {
  "core": "Up to 1 standard deviation",
  "shoulder": "1 to 2.5 standard deviations",
  "wing": "Beyond 2.5 standard deviations",
}
# The table of all rules: its data, and by block what each rule averages, at
# equal what, and whether it is always safe.
COLUMNS = ("spx-2026", "btc-2022-24")
RULES = (
  {"usual": "$V^2$, linear in time & $k$ & no"},
  {
    "strike": "$V^2$ & $k$ & no",
    "strike-event": "$V^2$ without the event & $k$ & no",
    "rays": "$V$ & $k/V$ & yes",
    "rays-variance": "$V^2$ & $k/V$ & yes",
    "rays-log": r"$\log V$ & $k/V$ & no",
    "shape": "$V^2/V(0)^2$ & $k/V(0)$ & no",
    "white": r"$\log V^2$ & $k/\sqrt T$ & no",
    "d1": "$V$ & $d_1$ & no",
    "d2": "$V$ & $d_2$ & no",
    "greater": r"greater of $V_a$, $\lambda V_b$ & $k$ & yes",
    "quantiles": "strikes & probability & yes",
    "normal": "normal volatility & $(K-F)/B$ & yes",
    "blend": "call prices & $k$ & yes",
  },
  {
    "implicit": r"\multicolumn{2}{@{}l}{one implicit step} & yes",
    "diffusion": r"\multicolumn{2}{@{}l}{local volatility constant in time}"
    " & yes",
    "bass": r"\multicolumn{2}{@{}l}{Bass construction} & yes",
  },
)
# The products of money-DATA, and those of money-short-DATA.
PRODUCTS = {
  ("digital", -1): "Digital call, $-1$ s.d.",
  ("digital", 0): r"\quad at the money",
  ("digital", 1): r"\quad $+1$ s.d.",
  ("variance", 0): "Variance swap",
  "": "",
  ("forward", 0): "Call that starts at the hidden expiry",
  ("local", -2): "Local volatility, $-2$ s.d.",
  ("local", 0): r"\quad at the money",
  ("local", 2): r"\quad $+2$ s.d.",
}
SHORT = {
  ("digital", 0): "Digital call, at the money",
  ("variance", 0): "Variance swap",
  ("forward", 0): "Call that starts at the hidden expiry",
  ("local", -2): "Local volatility, $-2$ s.d.",
}
# The windows and designs of stocks.py.
STOCKS = {
  ("before", "next"): "Before results & second expiry hidden",
  ("before", "ends"): " & first and last kept",
  ("ordinary", "next"): "Ordinary days & second expiry hidden",
  ("ordinary", "ends"): " & first and last kept",
  ("before", "across"): "Before results & event in between",
}
# The design that was added after the round is in stocks-levels only.
MONTHLY = {
  ("before", "monthly"): "Before results & weekly expiries hidden",
  ("ordinary", "monthly"): "Ordinary days & weekly expiries hidden",
}
# The classes of theta in rules_log.py.
GROWTH = {
  "<0.1": "below $0.1$",
  "0.1-0.25": "$0.1$ to $0.25$",
  "0.25-0.5": "$0.25$ to $0.5$",
  "0.5-1": "$0.5$ to $1$",
  ">1": "above $1$",
}
SPACE = r"\addlinespace"


def cells(*xs):
  return " & ".join(xs) + r"\\"


def fixed(xs, digits=3):
  return ["--" if pd.isna(x) else f"{x:.{digits}f}" for x in xs]


def pct(x):
  if pd.isna(x):
    return "--"
  n = round(100 * x)
  return f"${'-' if n < 0 else '+' if n else ''}{abs(n)}$"


def change(r, name="change"):
  """A change with its 95% interval, in percent, if there is an error at all."""
  ends = r[[name, f"{name}_lo95", f"{name}_hi95"]].astype(float)
  if not np.isfinite(ends).all():
    return "--"
  x, lo, hi = map(pct, ends)
  return f"{x} [{lo}, {hi}]"


def better(r):
  return f"{r.better:,.0f} of {r.days:,.0f}"


def outcome(passed):
  return "yes" if passed else r"\textbf{no}"


def without_price(n, what):
  return f" % {n:.0f} {what} without a price" if n else ""


def chains(tab, label):
  """The designs of a table in the order of CHAINS and the cells that start
  their rows, with the label on the first one only."""
  for design, chain in CHAINS.items():
    if design in tab.index:
      yield design, (label, chain)
      label = ""


def levels(tab, label):
  for design, start in chains(tab, label):
    r = tab.loc[design]
    means = [r.loc[level, c] for level in LEVELS for c in (BASE, RULE)]
    changes = (change(r.loc[level]) for level in ("power", "usual"))
    yield cells(*start, *fixed(means), *changes)


def same(tab, label):
  for design, start in chains(tab, label):
    r = tab.loc[design]
    yield cells(*start, *(change(r.loc[level]) for level in LEVELS))


def points(vol, inside, label):
  at = [("usual", BASE), ("power", BASE), ("power", RULE)]
  for design, start in chains(vol, label):
    v, share = (t.loc[design] for t in (vol, 100 * inside))
    means = fixed((v.loc[i] for i in at), 2)
    yield cells(*start, *means, *fixed((share.loc[i] for i in at), 0))


def gains(tab, labels):
  """A row per label, with both changes on each sparse chain."""
  for key, label in labels.items():
    if all((design, key) in tab.index for design in SPARSE):
      rows = [tab.loc[(design, key)] for design in SPARSE]
      yield cells(
        label, *(change(r, c) for r in rows for c in ("change", "same"))
      )


def monthly(tab):
  for region, label in REGIONS.items():
    if region in tab.index:
      r = tab.loc[region]
      yield cells(label, *fixed(r[[*THREE]]), change(r), change(r, "same"))


def local(tab, label):
  for design, start in chains(tab, label):
    r = tab.loc[design]
    yield cells(*start, *fixed(r[[*THREE]]), change(r), better(r))


def free(tab, label):
  """tab: rules_report.against."""
  tab = tab.sort_index()
  for design, start in chains(tab, label):
    r = tab.loc[(design, "beyond 14d")]
    error = fixed([r[RULE].iloc[0]])
    yield cells(*start, *error, *(change(r.loc[rule]) for rule in FREE))


def lines(tab, label):
  t = tab.reindex(["0-14d", "beyond 14d"])
  parts = zip(t[RULE], t[BASE], 100 * t.closer)
  row = [c for r, b, n in parts for c in (*fixed((r, b), 1), *fixed([n], 0))]
  yield cells(label, *row)


def maturity(exponents, skew, errors):
  classes = MATURITY[1]
  own = exponents.reindex(classes)
  yield cells(r"Exponent $\gamma$", *fixed(own.g, 2))
  ends = zip(fixed(own.lo95, 2), fixed(own.hi95, 2))
  yield cells(r"\quad 95\% interval", *(f"[{lo}, {hi}]" for lo, hi in ends))
  for design in SPARSE:
    yield SPACE
    factor = CHAINS[design].removeprefix("factor ")
    head = rf"\emph{{Expiries spaced by a factor {factor}}}"
    yield rf"\multicolumn{{{len(classes) + 1}}}{{l}}{{{head}}}\\"
    size, error = (t.loc[design].reindex(classes) for t in (skew, errors))
    for rule in (BASE, RULE):
      yield cells(rf"Skew, {THREE[rule]} (\%)", *fixed(size[f"{rule}_size"], 1))
    for rule, name in THREE.items():
      yield cells(f"Prices, {name}", *fixed(error[rule]))


def prices(errors):
  for design, (_, chain) in chains(errors, ""):
    error = errors.loc[design].reindex(MATURITY[1])
    for rule, name in THREE.items():
      yield cells(chain, name, *fixed(error[rule]))
      chain = ""


def weekends(errors, coins):
  for ds in coins:
    clocks = (errors.loc[name] for name in (f"{ds}:calendar", ds))
    first = [e.xs(MATURITY[1][0], level="maturity") for e in clocks]
    both = pd.concat(first, axis=1)
    for design, start in chains(both, NAMES[ds]):
      yield cells(*start, *fixed(both.loc[design]))


def spans(tab, label, others):
  """tab: rules_report.against. One row for each chain: `others` gives the
  cells after its name, from the rows of the chain."""
  for design, start in chains(tab, label):
    yield cells(*start, *others(tab.loc[design]))


def white(tab, label):
  def row(r):
    for span in ("beyond 14d", "within 14d"):
      if (span, "white") in r.index:
        c = r.loc[(span, "white")]
        yield from (*fixed(c[["base", RULE]]), change(c))
      else:
        yield from ("--",) * 3

  return spans(tab, label, row)


def mid(tab, label):
  def row(r):
    c = r.loc["beyond 14d"]
    means = c.base[["usual", BASE, "shape", "white"]]
    yield from fixed([*means, c[RULE].iloc[0]])
    yield from (change(c.loc[other]) for other in ("usual", BASE))

  return spans(tab, label, row)


def surfaces(tab):
  """tab: rules_report.surfaces for one fit and design."""
  cols = [c for c in tab if "below" in c]

  def row(rule, label):
    shares = (100 * tab.loc[rule, c] for c in cols)
    return cells(label, *("--" if np.isnan(x) else f"{x:.1f}" for x in shares))

  return by_block(tab.index, row)


def tested(errors, days):
  """The cells of tested-DATA after the chain. errors: fallback.scores by rule
  and what it is compared with, or None; days: a row of fallback.days."""
  shares = fixed(100 * days[["chains_fail", "nights_changed"]], 1)
  if errors is None:
    return ["--"] * 6 + shares
  mix, log = (errors.loc[r] for r in ("white-or-rays", "white-or-rays-log"))
  means = *mix.base[["white", RULE]], *(t.mix.iloc[0] for t in (mix, log))
  return [
    *fixed(means),
    *(change(mix.loc[r]) for r in (RULE, "white")),
    *shares,
  ]


def with_test(tab, days, label):
  """tab, days: rules_report.main's tables tested and tested_days, for a data
  set in its main clock and a fit."""
  yield cells(label, "nothing hidden", *tested(None, days.loc["all"]))
  for design, start in chains(tab, ""):
    r = tab.loc[(design, "beyond 14d")]
    yield cells(*start, *tested(r, days.loc[design]))


def violations(tab):
  """tab: rules_report.distinct."""
  tab = tab.xs("density", level="what")
  cols = [c for c in tab if c == "rows" or c.startswith("below")]

  def row(rule, label):
    parts = (tab.loc[(rule, where), cols] for where in ("everywhere", "quoted"))
    return cells(label, *(f"{n:,.0f}" for part in parts for n in part))

  return by_block(tab.index.unique("rule"), row)


def money(tab, products):
  """tab: rules_money.summary."""
  for key, label in products.items():
    if not key:
      yield SPACE
      continue
    full, thin = (tab.loc[(design, *key)] for design in ("one-out", "thin-0.4"))
    means = *full[["half", "size"]], *thin[["half", "size", "shape", "blend"]]
    yield cells(label, *fixed(means, 2))


def claim(r, spans):
  """The cells between the market and the outcome of a claim: chain, class of
  maturities if `spans`, what rays are compared with, both errors, the change
  and the days on which rays are better. Or one wide cell, on all pairs."""
  chain, *more = r.on.split(", ")
  if chain.endswith(" gaps"):
    pairs, bad = (int(part.split()[0]) for part in (chain, *more))
    failures = "1 failure" if bad == 1 else f"{bad or 'no'} failures"
    text = f"{pairs:,} pairs of smiles, {failures}"
    return [rf"\multicolumn{{{6 + spans}}}{{l}}{{{text}}}"]
  span = [SPANS[x] for x in more if x in SPANS] or ["all"]
  own = ", hidden level" if "own level" in more else ""
  return [
    CHAINS.get(chain, "full"),
    *(span if spans else []),
    AGAINST.get(r.claim, "usual rule") + own,
    *fixed((r[RULE], r[BASE])),
    pct(r.change),
    better(r),
  ]


def claims(tab, data):
  """tab: a round's table in rules_report.main. If it has the days from SINCE
  on as well, there is no class of maturities, and the change and the outcome
  on these days come last."""
  late = "since" in tab
  if late:
    tab, then = (tab[tab.since == day] for day in ("", SINCE))
    tab = tab.assign(then=then.change.to_numpy(), held=then.passed.to_numpy())
  for ds in data:
    for _, r in tab[tab.data == ds].iterrows():
      row = [*claim(r, not late), outcome(r.passed)]
      if late:
        row += ["" if "gaps" in r.on else pct(r.then), outcome(r.held)]
      yield cells(f"({r.claim[-1]})", MARKETS[ds[:3]], *row)


def by_block(found, row):
  """The row of every rule in `found`, in the order of RULES, with a space
  between their blocks."""
  parts = [[row(r, block[r]) for r in block if r in found] for block in RULES]
  for i, part in enumerate(filter(None, parts)):
    if i:
      yield SPACE
    yield from part


def rules(tab, columns, pairs):
  """tab: rules_report.every_rule by data set; columns: (data set, design);
  pairs: rules_report.densities over all data, or None."""
  data = {ds for ds, _ in columns}

  def row(rule, label):
    xs = fixed(tab.loc[(ds, rule), design] for ds, design in columns)
    if pairs is not None:
      at = BASE if rule == "usual" else rule
      xs += (
        [f"{pairs[c][at]:,.0f}" for c in ("negative", "quoted")]
        if at in pairs.index
        else ["--", "--"]
      )
    lost = sum(tab.loc[(ds, rule), "unpriced"] for ds in data)
    return cells(label, *xs) + without_price(lost, "hidden expiries")

  found = set.intersection(*(set(tab.loc[ds].index) for ds in data))
  return by_block(found, row)


def stocks(tab):
  """tab: stocks.others."""
  for at, label in STOCKS.items():
    fits = [tab.loc[(fit, *at, BASE)] for fit in (MAIN, f"{MAIN}-otm")]
    row = [c for r in fits for c in (*fixed(r[["base", RULE]]), change(r))]
    yield cells(label, f"{fits[0].snapshots:,.0f}", *row)


def stock_levels(tab):
  """tab: stocks.levels."""
  found = tab.index.droplevel(["level", "fit"])
  for at, label in (STOCKS | MONTHLY).items():
    if at not in found:
      continue
    r = {level: tab.loc[(level, MAIN, *at)] for level in (*LEVELS, "usual")}
    row = [
      c
      for level in LEVELS
      for c in (*fixed(r[level][["base", RULE]]), change(r[level]))
    ]
    yield cells(label, *row, change(r["usual"]))


def stock_usual(tab):
  """tab: stocks.levels."""
  found = tab.index.droplevel(["level", "fit"])
  for at, label in (STOCKS | MONTHLY).items():
    if at in found:
      r = tab.loc[("usual", MAIN, *at)]
      closes = f"{r.snapshots:,.0f}"
      yield cells(label, closes, *fixed(r[["base", RULE]]), change(r))


def stock_rules(tab):
  """tab: stocks.others. The error of a rule is its mean over the closes on
  which both the rule and RULE have a price."""
  at = [(fit, *design) for fit in (MAIN, SECOND) for design in STOCKS]
  errors, closes = (
    tab[c].unstack([0, 1, 2])[at] for c in ("base", "snapshots")
  )
  errors.loc[RULE] = tab[RULE].xs(BASE, level="against")
  lost = (closes.loc[BASE] - closes).sum(axis=1)

  def row(rule, label):
    note = without_price(lost.get(rule), "closes")
    return cells(label, *fixed(errors.loc[rule])) + note

  return by_block(errors.index, row)


def save(out, name, rows):
  """Write the file of a table, if it has any row."""
  if text := "\n".join(rows):
    path = Path(out) / f"{name.replace(':', '-')}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def write(tabs, out):
  """The files above, from the tables of rules_report.main by their name."""

  def put(name, rows):
    save(out, name, rows)

  usual = tabs["maturity"][BASE].rename("usual")
  errors = tabs["power_maturity"][[BASE, RULE]].join(usual)[[*THREE]]
  tabs = tabs | {"errors": errors}
  data = [*tabs["sample"].index]
  for ds in data:
    label = NAMES.get(ds.partition(":")[0], ds)
    part = {
      name: t.loc[ds]
      for name, t in tabs.items()
      if "data" in t.index.names and ds in t.index
    }
    days, expiries = part["sample"]
    put(f"data-{ds}", [f"{days:,.0f} & {expiries:.0f}"])
    level = part["levels"].loc[MAIN]
    put(f"levels-{ds}", levels(level, label))
    put(f"same-{ds}", same(level, label))
    if "levels_points" in part:
      inside = part["levels_inside"]
      put(f"points-{ds}", points(part["levels_points"], inside, label))
    years = part["robust"].index.unique("case").difference([*CASES])
    cases = CASES | {year: year for year in years}
    put(f"robust-{ds}", gains(part["robust"], cases))
    regions = part["region_far"]
    put(f"regions-{ds}", gains(regions, REGIONS))
    if "monthlies" in regions.index:
      put(f"monthly-{ds}", monthly(regions.loc["monthlies"]))
    if "local_rules" in part:
      put(f"local-{ds}", local(part["local_rules"], label))
    if len(part["lines"].index.unique("underlying")) == 1:
      put(f"lines-{ds}", lines(part["lines"].droplevel(0), label))
      if "exponents" in part and "skew" in part:
        own = part["exponents"].droplevel(0)
        put(f"maturity-{ds}", maturity(own, part["skew"], part["errors"]))
    put(f"prices-{ds}", prices(part["errors"]))
    if "white" in part["against"].index.unique("against"):
      put(f"white-{ds}", white(part["against"], label))
      if "against_mid" in part:
        put(f"mid-{ds}", mid(part["against_mid"], label))
    if "surfaces" in part:
      t = part["surfaces"].xs((MAIN, "all"), level=("fit", "design"))
      clock = t.index.unique("clock")[-1]  # trading time, if the data has it
      put(f"surfaces-{ds}", surfaces(t.loc[clock]))
    if "tested" in part:
      t = part["tested"].loc[MAIN].sort_index()
      d = part["tested_days"]
      d = d.loc[(d.index.unique("clock")[-1], MAIN)]
      put(f"tested-{ds}", with_test(t, d, label))
    if {*FREE} <= {*part["against"].index.unique("against")}:
      put(f"free-{ds}", free(part["against"], label))
    if "money" in part:
      put(f"money-{ds}", money(part["money"], PRODUCTS))
      put(f"money-short-{ds}", money(part["money"], SHORT))
  for i, (name, sets) in enumerate(ROUNDS.items(), 1):
    if {*sets} <= {*data}:
      put(f"claims-{i}", claims(tabs[name], sets))
  if "distinct_all" in tabs:
    put("violations", violations(tabs["distinct_all"]))
  coins = [ds for ds in NAMES if {ds, f"{ds}:calendar"} <= {*data}]
  put("weekends", weekends(errors, coins))
  tab = tabs["rules"]
  if "cycle" in tab and (
    found := [ds for ds in data if tab.loc[ds]["cycle"].notna().any()]
  ):
    put("rules-cycle", rules(tab, [(ds, "cycle") for ds in found], None))
  if {*COLUMNS} <= {*data}:
    at = [
      (ds, d)
      for ds in COLUMNS
      for d in CHAINS
      if d != "cycle" and tab.loc[ds][d].notna().any()
    ]
    put("rules", rules(tab, at, tabs.get("densities_all")))


def stock_tested(tab, days):
  """tab, days: the tables tested and tested_days of stocks.report."""
  tab = tab.sort_index().loc[("power", MAIN)]
  days = days.sort_index().loc[MAIN]
  for at, label in (STOCKS | MONTHLY).items():
    if at in days.index:
      d = days.loc[at]
      yield cells(label, f"{d.chains:,.0f}", *tested(tab.loc[at], d))


def condition(tab):
  """tab: the shares of rules_log.py for one fit."""
  for ds, label in NAMES.items():
    if (ds, "all") in tab.index:
      t = tab.loc[ds]
      first = f"{t.pairs['all']:,.0f}", *fixed([100 * t.rays["all"]], 1)
      yield cells(
        label, *first, *fixed(100 * t["log"].reindex(["all", *CHAINS]), 1)
      )


def falls(tab):
  """tab: the sizes of the falls of rules_log.py."""
  data = [ds for ds in NAMES if ds.startswith(("spx", "ndx", "rut"))]
  rows = {(ds, "all"): (NAMES[ds], "nothing hidden") for ds in data}
  rows |= {
    (ds, d): ("", CHAINS[d]) for ds in data for d in ("cycle", SPARSE[0])
  }
  rows["stocks", "each pair"] = "Single stocks", "all"
  for ds in [*data, "stocks"]:
    for at, start in rows.items():
      if at[0] == ds and at in tab.index:
        r = tab.loc[at]
        yield cells(
          *start,
          f"{r.pairs:,.0f}",
          f"{r['any']:,.0f}",
          *fixed(r[["any_median", "any_max"]]),
          f"{r.inner:,.0f}",
          *fixed(r[["inner_median", "inner_max", "half"]]),
          *fixed([100 * r.above], 0),
          f"{r.forced:,.0f}",
        )


def growth(tab):
  """tab: the pairs of single stocks by window and theta (rules_log.py)."""
  at = [(c, w) for w in ("before", "ordinary") for c in ("pairs", "fail")]
  n = tab[["pairs", "fail"]].unstack("window")
  n = n.reindex(index=[*GROWTH], columns=at).fillna(0)
  for name, label in GROWTH.items():
    yield cells(label, *(f"{x:,.0f}" for x in n.loc[name]))


def write_log(tabs, out):
  """The files on the tables of rules_log.report by their name."""
  save(out, "condition", condition(tabs["condition"].xs(MAIN, level="fit")))
  save(out, "falls", falls(tabs["falls"]))
  if f"falls_{SECOND}" in tabs:
    save(out, "falls-second", falls(tabs[f"falls_{SECOND}"]))
  if "stocks_theta" in tabs:
    save(out, "stocks-growth", growth(tabs["stocks_theta"]))


def write_stocks(tab, expiries, out, levels=None, tested=()):
  """The files on single stocks, from the table of stocks.others, the number of
  expiries of every close and, if the run has them, the table of stocks.levels
  and both of fallback.py."""
  tab = tab.sort_index()
  save(out, "data-stocks", [f"{len(expiries):,} & {expiries.mean():.0f}"])
  save(out, "stocks", stocks(tab))
  save(out, "stocks-rules", stock_rules(tab))
  if levels is not None:
    save(out, "stocks-levels", stock_levels(levels))
    save(out, "stocks-usual", stock_usual(levels))
  if tested:
    save(out, "stocks-tested", stock_tested(*tested))
