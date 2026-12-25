"""Rows of the paper's tables on the rules between expiries.

`write` turns the tables of rules_report.py into .tex files, so that nobody
types a number of docs/paper/averaging-smiles.tex by hand. A file has the rows
of one table for one data set, without a rule above or below, and is left out
if the report has no such table:

- errors-DATA, local-DATA: usual rule, equal strike, rays; change of the last
  one from the usual rule; days on which it is better. `local` is the error of
  the local volatility of the sparse chains;
- levels-DATA: equal strike and rays with the level linear in time, a power
  of time and the hidden expiry's own; change along rays at the second level,
  and from the usual rule;
- same-DATA: change along rays at the same level, for the three levels;
- points-DATA: usual rule, equal strike and rays in points of volatility, then
  the share of the quotes inside the spread in percent;
- robust-DATA, regions-DATA: on each of the two sparse chains, the change
  along rays from the usual rule and at the same level. The rows are the other
  choices of rules_report.robust and the regions of strikes;
- lines-DATA: distance of V(0)V'(0) from a line in V(0) and in V(0)^2, in
  percent, and the share of days on which the first is closer: within two
  weeks, then beyond;
- maturity-DATA: exponent of the skew, errors of the skew and of the prices, a
  column per class of maturity;
- rules: errors of every rule on COLUMNS, then the pairs of neighboring smiles
  of all data in which it gives a negative density, and those inside quotes. A
  comment ends the row of a rule that could not price some hidden expiries;
- money-DATA: the products of rules_money.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .rules_money import summary
from .rules_report import BASE, LEVELS, MATURITY, RULE

# Data sets by the start of their name.
NAMES = {
  "spx-2026": "SPX, 2026",
  "spx-test": r"SPX, July--Dec.\ 2025",
  "spx-dev": "SPX, Jan.--June 2025",
  "spx-2023-24": r"SPX, June 2023--Dec.\ 2024",
  "ndx": "Nasdaq-100, 2023--2026",
  "rut": "Russell 2000, 2023--2026",
  "btc-test": r"Bitcoin, July--Dec.\ 2025",
  "btc-2022-24": "Bitcoin, 2022--2024",
  "eth-test": r"Ether, July--Dec.\ 2025",
  "eth-2022-24": "Ether, 2022--2024",
}
CHAINS = {
  "one-out": "full",
  "monthlies": "monthly",
  "thin-0.4": "factor $2.2$",
  "thin-0.8": "factor $5$",
}
SPARSE = ("thin-0.4", "thin-0.8")
CASES = {
  "as scored": "As in the other tables",
  "one weight per expiry": "One weight for each hidden expiry",
  "blocks of 4 weeks": "Blocks of 4 weeks",
  "blocks of 13 weeks": "Blocks of 13 weeks",
  "CVI": "Smiles fitted by CVI",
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
COLUMNS = ("spx-2026", "btc-test:calendar")
RULES = (
  {"usual": "$V^2$, linear in time & $k$ & no"},
  {
    "strike": "$V^2$ & $k$ & no",
    "rays": "$V$ & $k/V$ & yes",
    "rays-variance": "$V^2$ & $k/V$ & yes",
    "rays-log": r"$\log V$ & $k/V$ & no",
    "shape": "$V^2/V(0)^2$ & $k/V(0)$ & no",
    "d1": "$V$ & $d_1$ & no",
    "d2": "$V$ & $d_2$ & no",
    "quantiles": "strikes & probability & yes",
    "normal": "normal volatility & $(K-F)/B$ & yes",
    "blend": "call prices & $k$ & yes",
    "library": "call prices, smiles inserted & $k$ & yes",
  },
  {
    "implicit": r"\multicolumn{2}{@{}l}{one implicit step} & yes",
    "diffusion": r"\multicolumn{2}{@{}l}{local volatility constant in time}"
    " & yes",
    "bass": r"\multicolumn{2}{@{}l}{Bass construction} & yes",
  },
)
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
SPACE = r"\addlinespace"


def cells(*xs):
  return " & ".join(xs) + r"\\"


def fixed(xs, digits=3):
  return ["--" if pd.isna(x) else f"{x:.{digits}f}" for x in xs]


def pct(x):
  n = round(100 * x)
  return f"${'-' if n < 0 else '+' if n else ''}{abs(n)}$"


def change(r, name="change"):
  """A change with its 95% interval, in percent, if there is an error at all."""
  ends = r[[name, f"{name}_lo95", f"{name}_hi95"]].astype(float)
  if not np.isfinite(ends).all():
    return "--"
  x, lo, hi = map(pct, ends)
  return f"{x} [{lo}, {hi}]"


def chains(tab, label):
  """The designs of a table in the order of CHAINS and the cells that start
  their rows, with the label on the first one only."""
  for design, chain in CHAINS.items():
    if design in tab.index:
      yield design, (label, chain)
      label = ""


def errors(far, label):
  for design, start in chains(far, label):
    r = far.loc[design]
    better = f"{r.better:.0f} of {r.days:.0f}"
    yield cells(*start, *fixed(r[["usual", BASE, RULE]]), change(r), better)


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


def lines(tab, label):
  t = tab.reindex(["0-14d", "beyond 14d"])
  parts = zip(t[RULE], t[BASE], 100 * t.closer)
  row = [c for r, b, n in parts for c in (*fixed((r, b), 1), *fixed([n], 0))]
  yield cells(label, *row)


def maturity(exponents, skew, usual, power):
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
    for label, tab, col, digits in (
      (r"Skew, $V^2$ at equal strike (\%)", skew, f"{BASE}_size", 1),
      (r"Skew, $V$ along rays (\%)", skew, f"{RULE}_size", 1),
      ("Prices, usual rule", usual, BASE, 3),
      ("Prices, $V^2$ at equal strike", power, BASE, 3),
      ("Prices, $V$ along rays", power, RULE, 3),
    ):
      yield cells(label, *fixed(tab.loc[design][col].reindex(classes), digits))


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
    note = f" % {lost:.0f} hidden expiries without a price" if lost else ""
    return cells(label, *xs) + note

  for i, block in enumerate(RULES):
    here = [r for r in block if all((ds, r) in tab.index for ds in data)]
    if i and here:
      yield SPACE
    yield from (row(r, block[r]) for r in here)


def money(tab):
  """tab: rules_money.summary."""
  for key, label in PRODUCTS.items():
    if not key:
      yield SPACE
      continue
    full, thin = (tab.loc[(design, *key)] for design in ("one-out", "thin-0.4"))
    means = *full[["half", "size"]], *thin[["half", "size", "shape", "blend"]]
    yield cells(label, *fixed(means, 2))


def write(tabs, results, out):
  """The files above, from the tables of rules_report.main by their name."""
  out = Path(out)
  out.mkdir(parents=True, exist_ok=True)

  def put(name, rows):
    path = out / f"{name.replace(':', '-')}.tex"
    path.write_text("\n".join(rows) + "\n")

  far = tabs["power_far"]
  data = list(far.index.unique("data"))
  for ds in data:
    label = next((v for k, v in NAMES.items() if ds.startswith(k)), ds)
    part = {
      name: t.loc[ds]
      for name, t in tabs.items()
      if "data" in t.index.names and ds in t.index
    }
    level = part["levels"].loc["lscw"]
    put(f"errors-{ds}", errors(part["power_far"], label))
    put(f"levels-{ds}", levels(level, label))
    put(f"same-{ds}", same(level, label))
    if "levels_points" in part:
      inside = part["levels_inside"]
      put(f"points-{ds}", points(part["levels_points"], inside, label))
    years = part["robust"].index.unique("case").difference([*CASES])
    cases = CASES | {year: year for year in years}
    put(f"robust-{ds}", gains(part["robust"], cases))
    put(f"regions-{ds}", gains(part["region_far"], REGIONS))
    if "local_rules" in part:
      put(f"local-{ds}", errors(part["local_rules"], label))
    if len(part["lines"].index.unique("underlying")) == 1:
      put(f"lines-{ds}", lines(part["lines"].droplevel(0), label))
      if "exponents" in part and "skew" in part:
        own = part["exponents"].droplevel(0)
        errs = (part[t] for t in ("skew", "maturity", "power_maturity"))
        put(f"maturity-{ds}", maturity(own, *errs))
    path = Path(results) / f"rules-money-{ds}.parquet"
    if path.exists():
      put(f"money-{ds}", money(summary(pd.read_parquet(path))))
  found = [ds for ds in COLUMNS if ds in data]
  if len(found) == len(COLUMNS):
    tab = tabs["rules"]
    at = [
      (ds, d) for ds in found for d in CHAINS if tab.loc[ds][d].notna().any()
    ]
    put("rules", rules(tab, at, tabs.get("densities_all")))
