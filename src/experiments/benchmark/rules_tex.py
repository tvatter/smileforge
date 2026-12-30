"""Rows of the paper's tables on the rules between expiries.

`write` turns the tables of rules_report.py into .tex files, so that nobody
types a number of the article or its supplement by hand. A file has the rows
of one table, without a rule above or below, and is left out if the report has
no such table. The smiles are those of the main fit (rules_run.MAIN) unless a
line says otherwise. Most tables compare averages at equal strike and along
rays with each volatility at the money of rules_report.LEVELS: with the
interpolated one, the usual rule and rays, then the same two rules with the
observed one. The other tables of the paper are from
docs/paper/numbers/make_numbers.py. For each data set:

- points-DATA: these four errors in points of volatility, then the four shares
  of the quotes inside the spread in percent;
- robust-DATA, regions-DATA: on each of the two sparse chains, the change from
  equal strike to rays with each volatility at the money. The rows are the other
  choices of rules_report.robust and the regions of strikes;
- monthly-DATA: by region of strikes on the monthly chain, with each volatility
  at the money both errors and their change;
- local-DATA: the same for the local volatility of the chains;
- lines-DATA: distance of V(0)V'(0) from a line in V(0) and in V(0)^2, in
  percent, and the share of days on which the first is closer: within two
  weeks, then beyond;
- maturity-DATA: exponent of the skew, errors of the skew and of the prices, a
  column per class of maturity;
- surfaces-DATA: on the chain that hides nothing (the design `all`), the share
  of days in percent on which a rule has a negative density for some pair of
  neighbors, everywhere and between the quoted strikes, each below 0 and below
  -0.001; then the same four for a total variance that falls in time;
- money-DATA: products of rules_money.py.

For several data sets, if the report has them all:

- violations: for every average, the pairs of neighboring smiles of all data
  with a negative density, the distinct pairs of expiries behind them, and
  those with a g below -0.001 and below -0.01; then the same four where the
  least g is inside the quotes.

`write_stocks` does the same with the comparisons of stocks.py, on STOCKS. All
rules have the observed volatility at the money:

- stocks: closes; errors at equal strike and along rays and their change, with
  the smiles fitted to calls, then to the options out of the money;
- stocks-rules: errors of every rule with the calls, for both fits.

`write_log` does the same with the tables of rules_log.py:

- condition: a row for each data set: the pairs of neighbors on the
  chain that hides nothing, and the share of them in percent that satisfies the
  condition for averages of V along rays, then a column per chain with the share
  that satisfies the one for averages of log V;
- falls, and falls-second with raw SVI: for each index the chain that
  hides nothing, `cycle` and the two sparse chains, then the single stocks
  with each pair of expiries once: the pairs of neighbors; those on which the
  total variance of White's rule falls in time between quoted strikes, the
  median and the largest fall in basis points, half the spread there, the share
  of the falls in percent that are larger, and the pairs on which the quotes
  force a fall;
- stocks-growth: the pairs of single stocks by theta, the growth of the total
  variance at the money. Before results, then on ordinary days: the pairs, and
  those on which the total variance of White's rule falls between quoted
  strikes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .rules_report import BASE, LEVELS, MATURITY, RULE
from .rules_run import MAIN, SECOND

# The data sets of the paper.
NAMES = {"spx": r"S\&P 500", "ndx": "Nasdaq-100", "rut": "Russell 2000"}
CHAINS = {
  "one-out": "full",
  "monthlies": "monthly",
  "cycle": "cycle",
  "thin-0.4": "factor $2.2$",
  "thin-0.8": "factor $5$",
}
SPARSE = ("thin-0.4", "thin-0.8")
# The rules that solve an equation for the prices.
MODELS = ("implicit", "diffusion", "bass")
# The names of the rules in every table of the paper, also in those of
# docs/paper/numbers/make_numbers.py. An average has the coordinate and then the
# quantity averaged. Averages of normal volatility along rays and the rules that
# average no volatility have words.
RULE_NAMES = {
  "strike": "$k$, $V^2$",
  "strike-event": "$k$, $V^2$ without the event",
  "rays": "$k/V$, $V$",
  "rays-variance": "$k/V$, $V^2$",
  "rays-log": r"$k/V$, $\log V$",
  "shape": "$k/V(0)$, $V^2/V(0)^2$",
  "white": r"$k/\sqrt T$, $\log V$",
  "d1": "$d_1$, $V$",
  "d2": "$d_2$, $V$",
  "greater": r"$k$, $\max(V_a,\lambda V_b)$",
  "quantiles": "strikes at equal probability",
  "normal": "normal volatility",
  "blend": "call prices",
  "implicit": "one implicit step",
  "diffusion": "local volatility constant in time",
  "bass": "Bass martingale",
}
# The names of the volatilities at the money.
LEVEL_NAMES = {"linear": "interpolated", "own": "observed"}
CASES = {
  "as scored": "As in the other tables, blocks of 4 weeks",
  "one weight per expiry": "One weight for each hidden expiry",
  "single weeks": "Single weeks",
  "blocks of 13 weeks": "Blocks of 13 weeks",
  "second fit": "Smiles of raw SVI",
  "no fit": "Smiles without a fit",
}
REGIONS = {
  "core": "Up to 1 standard deviation",
  "shoulder": "1 to 2.5 standard deviations",
  "wing": "Beyond 2.5 standard deviations",
}
# The table of all rules, in blocks. A row starts with the name of the rule, and
# says whether the rule is always safe.
SAFE = {
  *("rays", "rays-variance", "greater", "quantiles", "normal", "blend"),
  *("implicit", "diffusion", "bass"),
}
RULES = tuple(
  {r: f"{RULE_NAMES[r]} & {'yes' if r in SAFE else 'no'}" for r in block}
  for block in (
    [r for r in RULE_NAMES if r not in MODELS],
    MODELS,
  )
)
# The products of money-DATA.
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
# The windows and designs of stocks.py.
STOCKS = {
  ("before", "next"): "Before results & second expiry hidden",
  ("before", "ends"): " & first and last kept",
  ("ordinary", "next"): "Ordinary days & second expiry hidden",
  ("ordinary", "ends"): " & first and last kept",
  ("before", "across"): "Before results & event in between",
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


def without_price(n, what):
  return f" % {n:.0f} {what} without a price" if n else ""


def chains(tab, label):
  """The designs of a table in the order of CHAINS and the cells that start
  their rows, with the label on the first one only."""
  for design, chain in CHAINS.items():
    if design in tab.index:
      yield design, (label, chain)
      label = ""


def points(vol, inside, label):
  """vol, inside: rules_report.levels in two units."""
  for design, start in chains(vol, label):
    v, share = (
      [t.loc[(design, level), r] for level in LEVELS for r in (BASE, RULE)]
      for t in (vol, 100 * inside)
    )
    yield cells(*start, *fixed(v, 2), *fixed(share, 0))


def gains(tab, labels):
  """A row per label, with the change for each of LEVELS on each sparse
  chain."""
  for key, label in labels.items():
    if all((design, key) in tab.index for design in SPARSE):
      rows = [tab.loc[(design, key)] for design in SPARSE]
      yield cells(label, *(change(r, level) for r in rows for level in LEVELS))


def monthly(tab):
  for region, label in REGIONS.items():
    if region in tab.index:
      r = tab.loc[region]
      parts = (
        (*fixed(r[[f"{x}_{level}" for x in (BASE, RULE)]]), change(r, level))
        for level in LEVELS
      )
      yield cells(label, *(c for part in parts for c in part))


def local(tab, label):
  """tab: rules_report.far_errors."""
  for design, start in chains(tab.loc["linear"], label):
    rows = [tab.loc[(level, design)] for level in LEVELS]
    parts = ((*fixed(r[[BASE, RULE]]), change(r)) for r in rows)
    yield cells(*start, *(c for part in parts for c in part))


def lines(tab, label):
  t = tab.reindex(["0-14d", "beyond 14d"])
  parts = zip(t[RULE], t[BASE], 100 * t.closer)
  row = [c for r, b, n in parts for c in (*fixed((r, b), 1), *fixed([n], 0))]
  yield cells(label, *row)


def maturity(exponents, skew, errors):
  """errors: rules_report.table by level, design and maturity."""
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
    size = skew.loc[design].reindex(classes)
    for rule in (BASE, RULE):
      label = rf"Skew (\%): {RULE_NAMES[rule]}"
      yield cells(label, *fixed(size[f"{rule}_size"], 1))
    for level, name in LEVEL_NAMES.items():
      error = errors.loc[(level, design)].reindex(classes)
      for rule in (BASE, RULE):
        yield cells(f"Prices, {name}: {RULE_NAMES[rule]}", *fixed(error[rule]))


def surfaces(tab):
  """tab: rules_report.surfaces for one fit and design."""
  cols = [c for c in tab if "below" in c]

  def row(rule, label):
    shares = (100 * tab.loc[rule, c] for c in cols)
    return cells(label, *("--" if np.isnan(x) else f"{x:.1f}" for x in shares))

  return by_block(tab.index, row)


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
    means = *full[["half", "size"]], *thin[["half", "size", "blend"]]
    yield cells(label, *fixed(means, 2))


def by_block(found, row):
  """The row of every rule in `found`, in the order of RULES, with a space
  between their blocks."""
  parts = [[row(r, block[r]) for r in block if r in found] for block in RULES]
  for i, part in enumerate(filter(None, parts)):
    if i:
      yield SPACE
    yield from part


def stocks(tab):
  """tab: stocks.others."""
  for at, label in STOCKS.items():
    fits = [tab.loc[(fit, *at, BASE)] for fit in (MAIN, f"{MAIN}-otm")]
    row = [c for r in fits for c in (*fixed(r[["base", RULE]]), change(r))]
    yield cells(label, f"{fits[0].snapshots:,.0f}", *row)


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

  data = [*tabs["sample"].index]
  for ds in data:
    label = NAMES.get(ds.partition(":")[0], ds)
    part = {
      name: t.loc[ds]
      for name, t in tabs.items()
      if "data" in t.index.names and ds in t.index
    }
    if "levels_points" in part:
      inside = part["levels_inside"]
      put(f"points-{ds}", points(part["levels_points"], inside, label))
    put(f"robust-{ds}", gains(part["robust"], CASES))
    regions = part["region_far"]
    put(f"regions-{ds}", gains(regions, REGIONS))
    if "monthlies" in regions.index:
      put(f"monthly-{ds}", monthly(regions.loc["monthlies"]))
    if "local" in part:
      put(f"local-{ds}", local(part["local_rules"], label))
    if len(part["lines"].index.unique("underlying")) == 1:
      put(f"lines-{ds}", lines(part["lines"].droplevel(0), label))
      if "exponents" in part and "skew" in part:
        own = part["exponents"].droplevel(0)
        put(f"maturity-{ds}", maturity(own, part["skew"], part["maturity"]))
    if "surfaces" in part:
      t = part["surfaces"].xs((MAIN, "all"), level=("fit", "design"))
      put(f"surfaces-{ds}", surfaces(t))
    if "money" in part:
      put(f"money-{ds}", money(part["money"], PRODUCTS))
  if "distinct_all" in tabs:
    put("violations", violations(tabs["distinct_all"]))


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
  rows = {(ds, "all"): (NAMES[ds], "nothing hidden") for ds in NAMES}
  rows |= {(ds, d): ("", CHAINS[d]) for ds in NAMES for d in ("cycle", *SPARSE)}
  rows["stocks", "each pair"] = "Single stocks", "all"
  for ds in [*NAMES, "stocks"]:
    for at, start in rows.items():
      if at[0] == ds and at in tab.index:
        r = tab.loc[at]
        yield cells(
          *start,
          f"{r.pairs:,.0f}",
          f"{r.fail:,.0f}",
          *fixed([100 * r["median"]], 2),
          *fixed(100 * r[["max", "half"]], 1),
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


def write_stocks(tab, out):
  """The files on single stocks, from the table of stocks.others."""
  tab = tab.sort_index()
  save(out, "stocks", stocks(tab))
  save(out, "stocks-rules", stock_rules(tab))
