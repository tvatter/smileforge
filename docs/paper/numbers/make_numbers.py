"""Every number from Section 2 of the article on, and the rows of its tables.

  make paper-numbers RESULTS=DIR
  python -B docs/paper/numbers/make_numbers.py RESULTS [--out DIR] [--draft]

It needs the evaluation code, experiments.benchmark, on the path. RESULTS is a
folder of reports.py: links to the runs that combine.py has put together, with
one data set for each index, spx, ndx and rut, and one for the single stocks,
and to the statistics of smiles.py in smiles-DATASET.csv, and the reports on
them. The program names what is missing
and stops. The errors, the means over days and the bootstrap by blocks of weeks
are those of rules_report.py.

It reads the article and the supplement and writes what they use: numbers.tex,
with one macro for each number, and tables/NAME.tex for each \\rows{NAME}. The
rows are its own (OWN) or a copy from RESULTS/tables, and other files in tables/
are removed. The first line of every file has a hash of the results and the
commit of the evaluation code (`header`); checks/headers.py compares these
lines. A macro that the text uses and that is not defined here is an error, but
with --draft it is printed as "??". Those that the text does not use are listed.

All rules of a comparison have the same volatility at the money. The names of
the numbers with the interpolated one end with Int, and those with the observed
one with Obs.

A number is printed without its sign, since the text says "lower" or "higher".
So every number is put with the direction that the text gives it, and one below
zero contradicts the text. The program lists these and the other sentences that
no longer hold (`says`) after writing the files, and ends with the status 3.
Only the names with Lo and Hi or Low and High of a change that can have either
sign are printed with a minus sign.
"""

import argparse
import hashlib
import math
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
  from experiments.benchmark import rules_report as rr
  from experiments.benchmark import stocks as st
  from experiments.benchmark.rules_run import MAIN, SECOND
  from experiments.benchmark.rules_tex import LEVEL_NAMES, RULE_NAMES
except ImportError as error:
  sys.exit(
    f"no evaluation code ({error}): put the folder src with "
    "experiments/benchmark/rules_report.py on PYTHONPATH"
  )

PAPER = Path(__file__).resolve().parents[1]
TEXTS = ("averaging-smiles.tex", "supplement.tex")
RELATIONS = {"Rightarrow", "Leftarrow", "Leftrightarrow", "Vdash", "VDash"}
# The data sets of the indexes, their names in the tables and in the macros.
SPX, NDX, RUT = "spx", "ndx", "rut"
DATA = {SPX: r"S\&P 500", NDX: "Nasdaq-100", RUT: "Russell 2000"}
KEY = {SPX: "Spx", NDX: "Ndx", RUT: "Rut"}
CHAIN = {
  "cycle": "cycle",
  "monthlies": "monthly",
  "thin-0.4": "$2.2$",
  "thin-0.8": "$5$",
}
CH = {
  "thin-0.4": "Two",
  "thin-0.8": "Five",
}
SPARSE = ("thin-0.4", "thin-0.8")
CLOSE = ["symbol", "announcement", "day", "design"]
WHITE = "white"
OURS, EQUAL = (
  rr.RULE,
  rr.BASE,
)  # averages of V along rays, and of V^2 at strikes
SQUARE = "rays-variance"  # those of V^2 along rays
# The two volatilities at the money of rules_report.LEVELS, in the names of the
# macros. Every table has both, and every comparison has one for all rules.
LEVELS = {"linear": "Int", "own": "Obs"}
MAIN_RULES = (EQUAL, SQUARE, OURS)
PUBLISHED = ("quantiles", "diffusion", "implicit", "bass", "blend")
FREE = (OURS, SQUARE, "normal", *PUBLISHED)
COST = ("d1", "d2", "shape", WHITE)
LOOSE = (EQUAL, WHITE, "d1", "d2", "shape")
RULES = {*FREE, *LOOSE}
SHORT_NAME = {
  EQUAL: "Strike",
  SQUARE: "Square",
  "quantiles": "Prob",
  "normal": "Normal",
  "d1": "One",
  "d2": "Two",
  WHITE: "White",
  "shape": "Shape",
}
SIZE = 0.05  # of the test of Diebold and Mariano
GAP = r"\phantom{$^*$}"  # as wide as an asterisk
# The choices of rules_report.robust that the table on the cycle shows.
CASES = {
  "as scored": "As in the other tables, blocks of 4 weeks",
  "one weight per expiry": "One weight for each hidden expiry",
  "single weeks": "Single weeks",
  "blocks of 13 weeks": "Blocks of 13 weeks",
  "second fit": "Smiles of raw SVI",
  "no fit": "Smiles without a fit",
}
# The rules whose averages can have arbitrage, in the order of tab:surfaces.
CHECKED = (OURS, EQUAL, WHITE, "d1", "d2", "shape")
COLS = [
  "snapshot",
  "day",
  "underlying",
  "design",
  "fit",
  "e",
  "T",
  "T0",
  "T1",
  "rule",
  "n",
  "n_vol",
  *(unit + c for unit in ("", "mid_", "vol_") for c in rr.LEVELS.values()),
  "level",
  "own_level",
]
STOCKS = {
  ("before", "next"): "BeforeNext",
  ("before", "ends"): "BeforeEnds",
  ("ordinary", "next"): "OrdinaryNext",
  ("ordinary", "ends"): "OrdinaryEnds",
}
# The tables that this program computes.
OWN = (
  "samples",
  "usual",
  "usual-second",
  "free",
  "intervals",
  "variants",
  "cost",
  "changes",
  "loose",
  "loose-second",
  "rules-full",
  "surfaces",
  "surfaces-second",
  "robust-cycle",
  "maturity",
  "stocks-levels",
  "stocks-monthly",
  "stocks-local",
)
# The reports, and the data sets that are read from them.
FALLS = f"falls_{SECOND}"
STOCK_FALLS = ("stocks_windows", "stocks_sides")
REPORTS = [
  f"rules-report/{name}.csv"
  for name in (
    "sample",
    "exponents",
    "far",
    "maturity",
    "against_mid",
    "level",
    "levels_points",
    "levels_inside",
    "local_rules",
    "robust",
    "skew",
    "lines",
  )
] + ["rules-log/condition.csv"]
MONEY = "rules-report/money.csv"  # of the S&P 500 only
numbers, tables, notes, wrong = {}, {}, [], []


def used():
  """The macros \\nName and the tables \\rows{NAME} in the texts."""
  text = "\n".join((PAPER / name).read_text() for name in TEXTS)
  text = re.sub(r"(?<!\\)%.*", "", text)
  macros = set(re.findall(r"\\n([A-Z][A-Za-z]*)", text)) - RELATIONS
  return macros, set(re.findall(r"\\rows\{([^}]*)\}", text))


MACROS, ROWS = used()


def says(ok, sentence, *names):
  """Note a sentence that the numbers contradict. With names, it counts only if
  the text uses one of these macros."""
  if not ok and (not names or MACROS & {*names}):
    wrong.append(sentence)


def put(name, value, digits=0, sign=False):
  """The macro \\nName. Without `sign`, a value below zero contradicts the text
  (see the docstring), and its size is printed."""
  assert name.isalpha(), name
  assert name not in numbers, name
  says(math.isfinite(value), f"\\n{name} has no value", name)
  text = f"{value:,.{digits}f}"
  if not text.strip("-0.,"):
    text = text.lstrip("-")  # zero
  if not sign:
    says(
      not text.startswith("-"), f"\\n{name} is {text}: other direction", name
    )
    text = text.lstrip("-")
  text = text.replace(",", "{,}").replace("-", r"\ensuremath{-}")
  numbers[name] = text


def pct(name, value, **k):
  put(name, 100 * value, **k)


def up(value, digits=0):
  """The number rounded up, for a text that says "at most"."""
  return math.ceil(value * 10**digits - 1e-9) / 10**digits


def ratio(t, rule, base):
  """The mean error of a rule over that of another one, on the days of t on
  which both have a price."""
  m = t[[rule, base]].dropna().mean()
  return m[rule] / m[base]


def span(name, values, end="", **k):
  """The least and the largest of some shares or changes, in percent. Their
  names have Lo and Hi before `end`."""
  v = pd.Series([*values])
  pct(f"{name}Lo{end}", v.min(), **k)
  pct(f"{name}Hi{end}", v.max(), **k)


def needed(rows):
  """The files of RESULTS that this program reads."""
  return [
    *(
      f"rules-{ds}/{t}.parquet"
      for ds in DATA
      for t in ("errors", "smiles", "gaps", "fits")
    ),
    *(f"smiles-{ds}.csv" for ds in DATA),
    *REPORTS,
    MONEY,
    *(f"stocks/{t}.parquet" for t in ("errors", "gaps", "chains")),
    *(f"rules-log-{ds}.parquet" for ds in (*DATA, "stocks")),
    *(f"stocks/{t}.csv" for t in ("levels", "local", "rules")),
    *(f"rules-log/{t}.csv" for t in ("falls", FALLS, *STOCK_FALLS)),
    *(f"tables/{name}.tex" for name in sorted(rows)),
  ]


def missing(root, files):
  """What the folder of results lacks: files, or else columns, rules and chains
  in the files."""
  lost = [name for name in files if not (root / name).is_file()]
  if lost:
    return lost

  def check(name, columns, designs, rules=()):
    path = root / name
    short = {*columns} - {*pq.read_schema(path).names}
    if not short:
      at = ["design", "rule"] if rules else ["design"]
      t = pq.read_table(path, columns=at).group_by(at).aggregate([]).to_pandas()
      short = {*designs, *rules} - {*rr.cycles(t).design, *t.get("rule", ())}
    if short:
      lost.append(f"{name}: {', '.join(sorted(short))}")

  for ds in DATA:
    check(f"rules-{ds}/errors.parquet", COLS, ("one-out", *CHAIN), RULES)
  parts = [f"inner_{r}" for r in (*CHECKED, SQUARE)]
  parts += [f"growth_inner_{WHITE}", "ok_quoted", "reach_quoted"]
  for ds in DATA:
    check(f"rules-{ds}/gaps.parquet", parts, ("all", *CHAIN))
  for name in REPORTS:
    if short := {*DATA} - {*pd.read_csv(root / name).data}:
      lost.append(f"{name}: {', '.join(sorted(short))}")
  return lost


def header(root, files):
  """The first line of every file. The hash is the start of the SHA-256 of the
  sorted names of the files that were read, each with its own SHA-256."""
  total = hashlib.sha256()
  for name in sorted(files):
    with (root / name).open("rb") as f:
      one = hashlib.file_digest(f, "sha256").hexdigest()
    total.update(f"{name} {one}\n".encode())
  git = ["git", "-C", str(Path(rr.__file__).parent), "describe", "--always"]
  commit = subprocess.run(
    [*git, "--dirty", "--abbrev=7", "--exclude=*"],
    check=True,
    capture_output=True,
    text=True,
  ).stdout.strip()
  source, commits = root.name, root / "COMMITS.txt"
  if commits.is_file():  # those of the runs behind the reports
    source += f": {' '.join(commits.read_text().split())}"
  return (
    f"% Results {total.hexdigest()[:12]} ({source}), evaluation code {commit}. "
    "Written by numbers/make_numbers.py, do not edit."
  )


def load(root, ds, fit):
  """The errors of a data set with one fit."""
  only = [("fit", "=", fit), ("rule", "in", RULES)]
  path = root / f"rules-{ds}" / "errors.parquet"
  x = rr.cycles(pq.read_table(path, columns=COLS, filters=only).to_pandas())
  return x.assign(beyond=x["T"] * 365 > rr.SHORT)


def by_day(root, ds, fit):
  """The errors of the rules on each day, beyond two weeks: for each volatility
  at the money a table for every chain, with a column for each rule. And the
  days of the run."""
  x = load(root, ds, fit)
  parts = [*x[x.beyond].groupby("design", observed=True)]
  return {
    level: {(ds, d): rr.daily(g, value) for d, g in parts}
    for level, value in rr.LEVELS.items()
  }, x.day.nunique()


def every_day(root):
  """`by_day` of all indexes: E[fit][level][index, chain]."""
  jobs = [(root, ds, fit) for fit in (MAIN, SECOND) for ds in DATA]
  days = pd.read_csv(root / "rules-report/sample.csv").set_index("data").days
  found = {fit: {level: {} for level in LEVELS} for fit in (MAIN, SECOND)}
  with ProcessPoolExecutor(3) as pool:
    for (_, ds, fit), (part, n) in zip(jobs, pool.map(by_day, *zip(*jobs))):
      if fit == MAIN and n != days[ds]:
        sys.exit(
          f"rules-report/ is of another run than rules-{ds}/: other days"
        )
      for level, tabs in part.items():
        found[fit][level] |= tabs
  return found


def in_tables(days):
  """The rows of the tables: all chains but the full one."""
  return {k: t for k, t in days.items() if k[1] in CHAIN}


def report(root, name, index):
  """A table of rules-report/, for the smiles of the main fit."""
  t = pd.read_csv(root / "rules-report" / f"{name}.csv")
  if "fit" in t:
    t = t[t.fit == MAIN]
  return t.set_index(index).sort_index()


def cell(x, digits=3, bold=False):
  if pd.isna(x):
    return "--"
  t = f"{x:.{digits}f}"
  return rf"\textbf{{{t}}}" if bold else t


def row(*xs):
  return " & ".join(xs) + r"\\"


def share(x):
  """A share in percent, as the tables have it."""
  if pd.isna(x):
    return "--"
  return "$<1$" if 0 < x < 0.005 else f"{100 * x:.0f}"


def percent(x, digits=0):
  """A change in percent with its sign, but zero without one."""
  t = f"{100 * x:+.{digits}f}"
  return f"${t if t.strip('+-0.') else t[1:]}$"


def interval(c, digits=0):
  """A change with its 95% interval."""
  if not math.isfinite(c["change"]):
    return "--"
  ends = (percent(c[f"change_{end}"], digits) for end in ("lo95", "hi95"))
  return f"{percent(c['change'], digits)} [{', '.join(ends)}]"


def by_market(cells, chains=CHAIN, narrow=False):
  """Rows: market and chain, those that a market has. `cells` gives the other
  cells of a row. If `narrow`, the market has a line of its own above its
  chains, which saves a column."""
  for i, (ds, label) in enumerate(DATA.items()):
    if i:
      yield r"\addlinespace[2pt]"
    for d, chain in chains.items():
      if xs := cells(ds, d):
        if not narrow:
          yield row(label, chain, *xs)
        else:
          if label:
            yield rf"\multicolumn{{{len(xs) + 1}}}{{@{{}}l}}{{{label}}}\\"
          yield row(rf"\enspace {chain}", *xs)
        label = ""


def samples(root):
  """Table 1: the days of each index, and those of the single stocks, one for
  each company, on calls and in the first two designs."""
  t = pd.read_csv(root / "rules-report" / "sample.csv").set_index("data")
  for ds, label in DATA.items():
    days, expiries = t.loc[ds, ["days", "expiries"]]
    yield row(label, f"{days:,.0f}", f"{expiries:.0f}")
  only = [("fit", "==", MAIN), ("design", "in", ["next", "ends"])]
  t = pd.read_parquet(
    root / "stocks" / "errors.parquet", columns=CLOSE, filters=only
  )
  t = t.drop_duplicates(CLOSE[:3])
  c = pd.read_parquet(root / "stocks" / "chains.parquet")
  c = c[(c.options == "calls") & c.use].groupby(CLOSE[:3]).size()
  c = c.reindex(pd.MultiIndex.from_frame(t[CLOSE[:3]]))
  names = f"{t.symbol.nunique()} stocks"
  yield row(names, f"{len(t):,}", f"{c.mean():.0f}")


def panels(make, width):
  """The rows make(level) for each volatility at the money, below its name."""
  for i, level in enumerate(LEVELS):
    if i:
      yield r"\addlinespace"
    name = LEVEL_NAMES[level].capitalize()
    yield (
      rf"\multicolumn{{{width}}}{{@{{}}l}}{{\emph{{{name} volatility at the "
      r"money}}\\"
    )
    yield from make(level)


def tested(t, rule, ours):
  """The test of Diebold and Mariano between a rule and one of ours at the level
  SIZE, from their errors by day: 1 if the rule is farther from the quotes, -1
  if it is closer, and 0 if the test does not tell them apart."""
  c = rr.diebold_mariano(t[rule], t[ours])
  return int(np.sign(c["t"])) if c["p"] < SIZE else 0


def error_cells(t, rules, noise=True):
  """The errors of the rules on one chain, the smallest in bold. With `noise`
  they have the standard error of each in parentheses, and an asterisk at each
  rule that differs from the first one (`tested`)."""
  r = t[[*rules]].mean()
  xs = [cell(v, bold=f"{v:.3f}" == f"{r.min():.3f}") for v in r]
  if noise:
    each = [f"{rr.standard_error(t[k]):.2f}" for k in rules]
    star = ["$^*$" if tested(t, k, rules[0]) else GAP for k in rules[1:]]
    star = ["", *star]
    xs = [f"{x}{s}\\,({e})" for x, s, e in zip(xs, star, each)]
  return xs


def halves(days, rules):
  """Rows with the errors of the rules, with one volatility at the money and
  then with the other one. Bold numbers and asterisks are for each half."""

  def cells(ds, d):
    if (ds, d) not in days["own"]:
      return None
    return [c for v in LEVELS for c in error_cells(days[v][ds, d], rules)]

  return by_market(cells, narrow=True)


def errors(days, rules, noise=True):
  """The errors of the rules in two panels, by market and chain."""

  def one(level):
    def cells(ds, d):
      t = days[level].get((ds, d))
      return None if t is None else error_cells(t, rules, noise)

    return by_market(cells)

  return panels(one, len(rules) + 2)


def errors_across(days, rules):
  """The same with the rules below each other and the chains side by side."""

  def one(level):
    for i, ds in enumerate(DATA):
      if i:
        yield r"\addlinespace[2pt]"
      chains = [
        error_cells(days[level][ds, d], rules)
        if (ds, d) in days[level]
        else ["--"] * len(rules)
        for d in CHAIN
      ]
      for j, r in enumerate(rules):
        yield row("" if j else DATA[ds], RULE_NAMES[r], *(c[j] for c in chains))

  return panels(one, len(CHAIN) + 2)


def changes(days, rules, narrow=False):
  """The change of the error from each of the rules to V along rays, by level,
  data set, chain and rule, and the rows of a table with their intervals."""
  found = {
    (level, *k, r): rr.versus(t[OURS], t[r])
    for level in LEVELS
    for k, t in in_tables(days[level]).items()
    for r in rules
  }

  def one(level):
    def cells(ds, d):
      if (level, ds, d, rules[0]) in found:
        return [interval(found[level, ds, d, r]) for r in rules]
      return None

    return by_market(cells, narrow=narrow)

  return found, panels(one, len(rules) + (1 if narrow else 2))


def free_cells(days, level, ds, d):
  """The cells of tab:free for one chain: the errors, and next to those of the
  rule `bass` the share of the days on which it gives no price at some hidden
  expiry."""
  rules, t = (OURS, SQUARE, *PUBLISHED), days[level].get((ds, d))
  if t is None:
    return None
  xs = error_cells(t, rules)
  xs.insert(rules.index("bass") + 1, share(t.bass.isna().mean()))
  return xs


def full_chains(days):
  """Supplement: all rules on the full chains, one row for each rule, with one
  volatility at the money and then with the other one."""
  for rules in (FREE, LOOSE):
    if rules is LOOSE:
      yield r"\addlinespace"
    for r in rules:
      each = (days[v][ds, "one-out"][r].mean() for v in LEVELS for ds in DATA)
      yield row(RULE_NAMES[r], *map(cell, each))


def write_errors(E):
  """The tables with errors, and the paired changes of the supplement."""
  main, second = E[MAIN], E[SECOND]
  tables["usual"] = halves(main, MAIN_RULES)
  tables["usual-second"] = halves(second, MAIN_RULES)
  width = len(PUBLISHED) + 4
  tables["free"] = panels(
    lambda v: by_market(partial(free_cells, main, v), narrow=True), width
  )
  tables["variants"] = errors_across(main, (OURS, "normal"))
  tables["cost"] = errors(main, (OURS, SQUARE, *COST))
  loose = (OURS, *LOOSE)
  tables["loose"] = errors(main, loose, noise=False)
  tables["loose-second"] = errors(second, loose, noise=False)
  tables["rules-full"] = full_chains(main)
  free, tables["intervals"] = changes(main, (SQUARE, *PUBLISHED), True)
  cost, tables["changes"] = changes(main, (EQUAL, *COST))
  return free | cost


def outcomes(days, rule, ours=OURS):
  """The rows of the tables in which `ours` is closer to the quotes than a rule,
  and those in which it is farther, by the test of `tested`."""
  found = {k: tested(t, rule, ours) for k, t in in_tables(days).items()}
  return tuple({k for k, v in found.items() if v == s} for s in (1, -1))


def pool(name, end, days, rule, base, side=0):
  """The change of the error from `base` to `rule` over all rows, with the ends
  of its interval. With `side` the number is its size in this direction, and
  otherwise its name has `Sign`."""
  c = rr.pooled([*in_tables(days).values()], rule, base)
  s, digits = side or 1, 0 if abs(c["change"]) > 0.1 else 1
  sign = "" if side else "Sign"
  pct(f"{name}{sign}{end}", s * c["change"], digits=digits, sign=not side)
  ends = sorted(s * c[f"change_{e}"] for e in ("lo95", "hi95"))
  for x, v in zip(("Lo", "Hi"), ends):
    pct(f"{name}{x}{end}", v, digits=digits, sign=True)
  notes.append(f"all rows, {name}{end}: {base} to {rule} {interval(c, 1)}")
  return c


def named(keys):
  return ", ".join(" ".join(k) for k in sorted(keys)) or "none"


def comparisons(E):
  """The numbers of Section 4 on the indexes beyond two weeks, with either
  volatility at the money."""
  rows = {level: in_tables(tabs) for level, tabs in E[MAIN].items()}
  mean = {v: {k: t.mean() for k, t in x.items()} for v, x in rows.items()}
  put("Rows", len(mean["own"]))
  sparse = [(ds, d) for ds in DATA for d in SPARSE]
  cycle = [(ds, "cycle") for ds in DATA]
  for level, end in LEVELS.items():
    days, e, tab = E[MAIN][level], mean[level], rows[level]
    gain = {
      r: {k: 1 - x[r] / x[EQUAL] for k, x in e.items()} for r in (OURS, SQUARE)
    }
    for r, name in ((OURS, "Gain"), (SQUARE, "GainSquare")):
      span(f"{name}Rows", gain[r].values(), end)
      span(f"{name}Cycle", [gain[r][k] for k in cycle], end)
    # the test against every rule, with V and with V^2 along rays
    won = {r: outcomes(days, r) for r in RULES - {OURS}}
    square = {r: outcomes(days, r, SQUARE) for r in (EQUAL, *PUBLISHED, *COST)}
    for r, name in SHORT_NAME.items():
      put(f"Test{name}Ours{end}", len(won[r][0]))
      put(f"Test{name}Other{end}", len(won[r][1]))
    for text, all_of in (("V", won), ("V^2", square)):
      for r, (ours, other) in all_of.items():
        notes.append(
          f"test {end}, {text} along rays and {r}: closer in {len(ours)} rows, "
          f"farther in {len(other)} ({named(other)}), no difference: "
          + named({*e} - ours - other)
        )
    put(f"SquareStrikeOurs{end}", len(square[EQUAL][0]))
    put(f"SquareStrikeOther{end}", len(square[EQUAL][1]))
    put(f"SquareFarther{end}", sum(x[SQUARE] > x[OURS] for x in e.values()))
    # the four rules that solve an equation or average prices
    far = [ratio(t, r, OURS) for t in tab.values() for r in PUBLISHED[1:]]
    put(f"RestLo{end}", min(far), 1)
    put(f"RestHi{end}", max(far), 1)
    one = {(SPX, "monthlies", "diffusion")} if level == "linear" else set()
    says(
      all(ratio(t, r, EQUAL) > 1 for t in tab.values() for r in PUBLISHED[1:])
      and {(*k, r) for r in PUBLISHED[1:] for k in {*e} - won[r][0]} == one,
      f"4.4: four published rules are farther, with one exception ({end})",
    )
    prob = [ratio(tab[k], "quantiles", OURS) - 1 for k in sparse]
    span("FreeProb", prob, end)
    says(
      min(prob) > 0,
      "4.4: rays are closer than equal probability on the sparse chains "
      f"({end})",
    )
    says(
      won[EQUAL][1] <= {(SPX, "cycle"), (SPX, "monthlies")},
      f"4.2: where equal strike is closer than rays by the test ({end})",
    )
    says(not won[WHITE][1], f"4.5: White's rule is closer in no row ({end})")
    normal = [ratio(t, "normal", OURS) - 1 for t in tab.values()]
    put(f"NormalCloser{end}", sum(v < 0 for v in normal))
    pct(f"NormalBest{end}", up(-min(normal), 2))
    pct(f"NormalWorst{end}", max(normal))
    shape = [ratio(t, "shape", OURS) - 1 for t in tab.values()]
    pct(f"ShapeBest{end}", -min(shape))
    pct(f"ShapeWorst{end}", max(shape))
    more = [ratio(tab[SPX, d], r, OURS) for d in SPARSE for r in PUBLISHED]
    put(f"MoreLo{end}", min(more), 1)
    put(f"MoreHi{end}", max(more), 1)
    # over all rows
    pool("PoolStrike", end, days, OURS, EQUAL, -1)
    pool("PoolWhite", end, days, OURS, WHITE, -1)
    pool("PoolProb", end, days, "quantiles", OURS, 1)
    pool("PoolSquare", end, days, SQUARE, OURS, 1)
    c = pool("PoolNormal", end, days, "normal", OURS)
    if end == "Int":
      says(abs(c["change"]) < 0.01, "4.4: normal volatility is level with ours")
    pool("PoolSquareStrike", end, days, SQUARE, EQUAL, -1)
    c = pool("PoolShape", end, days, OURS, "shape")
    pct(f"PoolShape{end}", c["change"], digits=1)
    for r in ("d1", "d2"):  # farther only from equal d1, and interpolated
      name, side = SHORT_NAME[r], 1 if (level, r) == ("linear", "d1") else -1
      c = pool(f"Pool{name}", end, days, OURS, r)
      pct(f"Pool{name}{end}", side * c["change"], digits=1)
      pool(f"PoolSquare{name}", end, days, SQUARE, r, 1)
  # what only one of the two says
  own, line = mean["own"], mean["linear"]
  says(
    sum(x[WHITE] <= x[OURS] for x in (*own.values(), *line.values())) == 1,
    "supplement: White's rule is farther in every row of tab:loose but one",
  )
  strike = {v: outcomes(E[MAIN][v], EQUAL) for v in LEVELS}
  says(strike["own"][0] == {*own}, "4.2: observed, rays are closer in all rows")
  says(
    all(x[SQUARE] > x[OURS] for x in own.values()),
    "4.2: observed, averages of V^2 are farther than those of V in every row",
  )
  says(
    strike["linear"][0] <= {*sparse}
    and strike["linear"][1] == {(SPX, "cycle"), (SPX, "monthlies")},
    "4.2: interpolated, where rays are closer and farther "
    f"({strike['linear']})",
  )
  two = [line[SPX, d] for d in ("cycle", "monthlies")]
  for x, name in zip(two, ("Cycle", "Monthly")):
    pct(f"Loss{name}SpxInt", x[OURS] / x[EQUAL] - 1)
  lost = [x[SQUARE] / x[EQUAL] - 1 for x in two]
  pct("LossSquareSpxInt", lost[0])
  says(
    round(100 * lost[0]) == round(100 * lost[1]),
    f"4.2: V^2 along rays loses as much on both chains of the S&P 500 ({lost})",
  )
  delta = [x[r] / x[EQUAL] - 1 for x in two for r in ("d1", "d2")]
  span("LossDeltaSpx", delta, "Int")
  ours, other = outcomes(E[MAIN]["linear"], "quantiles")
  closer = outcomes(E[MAIN]["own"], "quantiles")[1]
  says(
    all(d == "monthlies" for _, d in closer) and len(closer) == 2,
    f"4.4: observed, where equal probability is closer ({named(closer)})",
  )
  says(
    ours <= {*sparse} and other == {*line} - {*sparse},
    f"4.4: interpolated, where equal probability is closer ({named(other)})",
  )
  says(
    {*sparse} <= outcomes(E[MAIN]["own"], "normal")[0],
    "C: observed, normal volatility is farther on every sparse chain",
  )
  normal = outcomes(E[MAIN]["linear"], "normal")[1]
  says(
    normal == {*line} - {*sparse},
    f"4.4: interpolated, where normal volatility is closer ({named(normal)})",
  )
  full = [
    abs(t[OURS].mean() - t[EQUAL].mean())
    for tabs in E[MAIN].values()
    for (_, d), t in tabs.items()
    if d == "one-out"
  ]
  put("FullMost", math.ceil(1000 * max(full)) / 1000, 3)
  # the days without a price
  lost, moved = {}, []
  for k, t in in_tables(E[MAIN]["own"]).items():
    rules = [OURS, SQUARE, *PUBLISHED]
    lost[k] = t[[*rules, "normal"]].isna().mean()
    for level, tabs in E[MAIN].items():
      t = tabs[k]
      orders = [
        x[rules].mean().sort_values().index for x in (t, t[t.bass.notna()])
      ]
      swapped = {*orders[0][orders[0] != orders[1]]}
      if swapped:
        error = t.loc[t.bass.notna(), [*swapped]].mean()
        moved.append((level, *k, swapped, error.max() / error.min() < 1.01))
  lost = pd.DataFrame(lost).T
  says(
    not lost[[OURS, SQUARE, "quantiles", "blend"]].any(axis=None),
    "4.4: averages have a price on all days",
  )
  says(
    moved == [("own", NDX, "thin-0.4", {"bass", "blend"}, True)],
    f"S: the order of the rules without these days ({moved})",
  )
  put("RestNone", up(100 * lost[["diffusion", "implicit"]].max(axis=None)))
  put("NormalNone", up(100 * lost.normal.max()))
  says(
    {ds for ds, _ in lost.index[lost.normal > 0]} == {NDX},
    "C: normal volatility has no price on some days of the Nasdaq-100 only",
  )
  notes.append(f"largest share of days without a price: {lost.max().to_dict()}")


def intervals_and_tests(E, change):
  """4.5 and the supplement: the single rows of `changes`, and how often the
  intervals and the test do not agree."""
  delta = [c["change"] for k, c in change.items() if k[-1] in ("d1", "d2")]
  pct("CostDeltaBest", -min(delta))
  pct("CostDeltaWorst", max(delta))
  apart = []
  for (level, ds, d, r), c in change.items():
    side = int(c["change_hi95"] < 0) - int(c["change_lo95"] > 0)
    if side != tested(E[MAIN][level][ds, d], r, OURS):
      apart.append((level, ds, d, r))
  put("TestPairs", len(change))
  put("TestApart", len(apart))
  notes.append(f"the interval and the test do not agree: {apart}")
  for level, end in LEVELS.items():
    part = {k[1:]: c for k, c in change.items() if k[0] == level}
    up = {k for k, c in part.items() if not c["change_hi95"] < 0}
    but = {
      (NDX, "thin-0.4", SQUARE),
      (SPX, "monthlies", "diffusion"),
      (SPX, "thin-0.8", "quantiles"),
    }
    says(
      {
        k
        for k in up
        if k[-1] in (SQUARE, *PUBLISHED[1:])
        or (k[-1] == "quantiles" and k[1] in SPARSE)
      }
      == (but if level == "linear" else set()),
      f"supplement: the intervals that are below zero ({end})",
    )
    notes.append(f"interval not below zero {end}: {named(up)}")


def dependence(E):
  """4.1: why the intervals draw four weeks together. Over the rows of the
  tables and the rules, the correlation of the differences between a rule and
  rays in one week and the next, and the standard errors from single weeks over
  those from four."""
  near, ratio = [], []
  for tabs in E[MAIN].values():
    for t in in_tables(tabs).values():
      for r in RULES - {OURS}:
        d = (t[r] - t[OURS]).dropna()
        week = d.groupby(rr.blocks(d.index, 1)).mean()
        near.append(week.corr(week.shift().reindex(week.index)))
        ratio.append(rr.standard_error(d, 1) / rr.standard_error(d))
  near, ratio = np.median(near), np.median(ratio)
  notes.append(
    f"weekly differences: correlation {near:.2f} with the week before, "
    f"standard errors from single weeks {ratio:.2f} of those from four"
  )
  says(0.5 < near < 0.7, f"4.1: a correlation of about 0.6 ({near:.2f})")
  says(0.6 < ratio < 0.75, f"supplement: about a third too small ({ratio:.2f})")


def with_svi(root, E):
  """4.2 and the supplement: the conclusions with raw SVI, and how close both
  fits come to the quotes."""
  days = E[SECOND]["own"]
  e = {k: t.mean() for k, t in in_tables(days).items()}
  gains = {
    r: {k: 1 - x[r] / x[EQUAL] for k, x in e.items()} for r in (OURS, SQUARE)
  }
  span("SviGainRows", gains[OURS].values(), "Obs")
  for name, chains in (("Cycle", ("cycle",)), ("Sparse", SPARSE)):
    for square, r in (("", OURS), ("Square", SQUARE)):
      v = [v for k, v in gains[r].items() if k[1] in chains]
      span(f"Svi{square}{name}", v, "Obs")
  few = [k for k in e if k[1] != "monthlies"]
  rest = [ratio(days[k], r, EQUAL) for k in few for r in PUBLISHED[1:]]
  put("SviFreeLoObs", min(rest), 1)
  put("SviFreeHiObs", max(rest), 1)
  says(min(rest) > 1, "supplement: SVI, four rules are behind equal strike")
  lost = pd.DataFrame({k: days[k][[*PUBLISHED[1:]]].isna().mean() for k in few})
  lost = lost.T.max()
  pct("SviBassNone", lost.bass)
  pct("SviDiffusionNone", lost.diffusion)
  says(not lost[["blend", "implicit"]].any(), "supplement: SVI, days left out")
  for r in (EQUAL, WHITE, "d1", "d2", "shape"):
    pool(f"Pool{SHORT_NAME[r]}", "SecondObs", days, OURS, r)
  # the test on every row, and where it has another outcome than with CVI
  turned = []
  for level in LEVELS:
    for r in (EQUAL, SQUARE, *COST, *PUBLISHED):
      a, b = (outcomes(E[fit][level], r) for fit in (MAIN, SECOND))
      turned += [(level, r, k) for k in (a[0] & b[1]) | (a[1] & b[0])]
      if r == EQUAL:
        notes.append(
          f"SVI, {level}: rays closer than equal strike in {len(b[0])} rows, "
          f"farther in {len(b[1])} ({named(b[1])}), no difference: "
          + named({*e} - b[0] - b[1])
        )
  says(not turned, f"supplement: SVI, no difference turns round ({turned})")
  s = pd.concat(
    pd.read_csv(root / f"smiles-{ds}.csv") for ds in DATA
  ).set_index(["fit", "data"])
  every = s.groupby("fit")[["fits", "failed", "smiles", "without"]].sum()
  notes.append(
    "smiles: "
    + "; ".join(
      f"{fit}, {r.fits:,} fits, {r.failed} without a solution, {r.smiles:,} "
      f"smiles, {r.without} with neither condition at some strike"
      for fit, r in every.iterrows()
    )
  )
  says(not every.failed.any(), "supplement: every fit has a solution")
  says(
    not every.without[SECOND], "supplement: the conditions of the SVI smiles"
  )
  # Between the quotes all smiles satisfy one (`violations`).
  put("CviWithout", every.without[MAIN])
  put("SviSmiles", every.smiles[SECOND])
  says(
    every.smiles[MAIN] == every.smiles[SECOND],
    "supplement: as many smiles with either fit",
  )
  for fit, end in ((SECOND, ""), (MAIN, "Main")):
    one = s.loc[(fit, SPX)]
    put(f"SviOff{end}", one.off)
    pct(f"SviInside{end}", one.inside, digits=1 if end else 0)
  for ds in (NDX, RUT):
    pct(f"SviInside{KEY[ds]}", s.inside[SECOND, ds])


def in_volatility(root):
  """4.2 and the supplement: errors in basis points of volatility, the quotes
  whose spread contains the price, the distance to the mid, and the
  interpolated volatility at the money, all beyond two weeks."""
  v = report(root, "levels_points", ["design", "level", "data"])
  v = 100 * v.loc[("cycle", "own")]
  for name, r in (("Strike", EQUAL), ("Rays", OURS)):
    put(f"PointsCycle{name}LoObs", v[r].min())
    put(f"PointsCycle{name}HiObs", v[r].max())
  v = report(root, "levels_inside", ["data", "design", "level"])
  pct("InsideRaysObs", v.loc[(SPX, "cycle", "own"), OURS])
  pct("InsideStrikeObs", v.loc[(SPX, "cycle", "own"), EQUAL])
  v = report(
    root, "against_mid", ["data", "design", "level", "span", "against"]
  )
  for d in SPARSE:
    pct(f"Mid{CH[d]}", -v.loc[(SPX, d, "own", "beyond 14d", EQUAL), "change"])
  x = pd.read_parquet(
    root / f"rules-{SPX}" / "errors.parquet",
    columns=["snapshot", "design", "e", "T", "level", "own_level"],
    filters=[("fit", "==", MAIN), ("rule", "==", OURS)],
  )
  x = x[x.design.str.startswith("cycle") & (365 * x["T"] > rr.SHORT)]
  x = x.drop_duplicates(["snapshot", "design", "e"])
  off = np.sqrt(x.level / x["T"]) - np.sqrt(x.own_level / x["T"])
  pct("MoneyHighCycle", (off > 0).mean())
  put("MoneyOffCycle", 1e4 * off.mean())
  high = report(root, "level", ["data", "design", "maturity"])
  high = high.loc[(SPX, "cycle", "beyond 14d"), "high"]
  says(
    abs(high - (off > 0).mean()) < 1e-9,
    "4.2: the volatility at the money is that of rules-report/level.csv",
  )


def greater(root):
  """4.4: the rule at equal strike that always excludes arbitrage."""
  t = report(root, "far", ["data", "level", "design"])
  t = t.loc[([*DATA], slice(None), [*CHAIN]), :]
  put("GreaterLeast", math.floor((t.greater / t[OURS]).min()))


def violations(gaps):
  """4.5: distinct pairs of neighboring expiries with a negative density between
  the quotes of both, over both fits and all chains."""
  g = pd.concat(gaps.values())
  key = ["underlying", "day", "T0", "T1"]
  put("Pairs", len(g.drop_duplicates(key)))
  bad = {
    r: len(g[g[f"inner_{r}"] < -1e-9].drop_duplicates(key))
    for r in ("rays", SQUARE, "strike")
  }
  says(
    not (bad["rays"] or bad[SQUARE]),
    "4.5: averages along rays add no arbitrage",
  )
  put("BadUsual", bad["strike"])
  says(
    not (g[g.fit == SECOND].inner_strike < -1e-9).any(),
    "4.5: the usual rule fails with CVI only",
  )
  delta = (g.inner_d1 < -1e-9) | (g.inner_d2 < -1e-9)
  put("BadDelta", len(g[delta].drop_duplicates(key)))
  reach = g.groupby("fit").reach_quoted.max()
  put("ReachIndex", up(reach.max(), 1), 1)
  says(
    len({up(v, 1) for v in reach}) == 1,
    f"2.2: the greatest V^2 - k V V' is the same with either fit ({reach})",
  )
  says(g.ok_quoted.all(), "2.2: all pairs satisfy the condition")


def fails(g, rule):
  """The pairs of smiles g between which a rule has arbitrage at some date and
  strike between the quotes of both: a negative density, or a total variance
  that falls in time."""
  found = [c for c in (f"inner_{rule}", f"growth_inner_{rule}") if c in g]
  return (g[found] < -1e-9).any(axis=1)


def surface_rows(gaps, fit):
  """The share of the days on which the surface of a rule has arbitrage between
  the quotes: a dictionary, and the rows of a table. A day of the chain `cycle`
  has a surface for each of the three cycles, and all of them count."""
  chains = {"all": "all expiries"} | CHAIN
  chains |= {d: f"factor {CHAIN[d]}" for d in SPARSE}
  found, lines = {}, []
  for ds, label in DATA.items():
    if lines:
      lines.append(r"\addlinespace[2pt]")
    g = gaps[ds]
    g = rr.cycles(g[g.fit == fit])
    for design in chains:
      y, cells = g[g.design == design], []
      for r in CHECKED:
        v = fails(y, r).groupby([y.snapshot, y.part]).any().mean()
        found[ds, design, r] = v
        cells.append(share(v))
      lines.append(row(label, chains[design], *cells))
      label = ""
      notes.append(f"surfaces {fit} {ds} {design}: {y.snapshot.nunique()} days")
  return found, lines


def surfaces(gaps):
  """tab:surfaces of the supplement, with either fit."""
  found, tables["surfaces"] = surface_rows(gaps, MAIN)
  other, tables["surfaces-second"] = surface_rows(gaps, SECOND)
  # White's rule between all expiries: the share of the days with arbitrage
  first, second = (
    {ds: v[ds, "all", WHITE] for ds in DATA} for v in (found, other)
  )
  for name, v in (("White", first), ("Second", second)):
    span(f"Days{name}", v.values())
    notes.append(
      f"days with a failure of White's rule between all expiries, {name}: "
      + ", ".join(f"{k} {x:.3f}" for k, x in v.items())
    )
    pct(f"Days{name}Spx", v[SPX])
  says(
    all((first[ds] < second[ds]) == (ds == SPX) for ds in DATA),
    "supplement: with raw SVI White's rule fails on more days of the S&P 500 "
    "and on fewer of the two other indexes",
  )
  says(
    all(abs(found[ds, "all", "shape"] - first[ds]) < 0.06 for ds in DATA),
    "supplement: the shape fails on about as many days as White's rule",
  )
  span("DaysShape", (found[ds, "all", "shape"] for ds in DATA))
  chains = {"Cycle": ["cycle"], "Sparse": SPARSE, "Monthly": ["monthlies"]}
  for v, end in ((found, ""), (other, "Second")):
    pct(f"DaysUsual{end}", max(v[ds, "all", EQUAL] for ds in DATA))
    says(
      all(x == 0 for (_, _, r), x in v.items() if r == OURS),
      f"4.5: averages of V along rays add no arbitrage ({end})",
    )
    for name, few in chains.items():
      most = max(v[ds, d, WHITE] for ds in DATA for d in few)
      pct(f"DaysWhite{name}Most{end}", up(most, 3), digits=1)
    says(
      all(
        v[ds, d, WHITE] < v[ds, "all", WHITE] / 2 for ds in DATA for d in CHAIN
      ),
      "1: White's rule fails on less than half as many days where few "
      f"expiries are kept ({end})",
    )
  # the pairs of the S&P 500, all expiries kept
  g = gaps[SPX]
  g = g[g.design == "all"]
  assert not g.duplicated(["snapshot", "fit", "T0", "T1"]).any()
  y = fails(g, WHITE).groupby(g.fit).mean()
  pct("PairShareWhite", y[MAIN])
  pct("PairShareWhiteSecond", y[SECOND])


def condition(root):
  """The condition for averages of V along rays holds for all pairs of
  neighboring smiles, between all expiries and on the other chains."""
  name = "rules-log/condition.csv"
  t = pd.read_csv(root / name)
  least = t[t.data.isin(DATA)].rays.min()
  says(least == 1, f"2.2: all pairs satisfy the condition (least {least:.5f})")


def falls(root):
  """How far the total variance of White's rule falls between quoted strikes, in
  basis points of volatility (rules_log.py). The largest fall, and whether one
  is larger than half the spread, are over all chains of all indexes."""
  log = {ds: pd.read_parquet(root / f"rules-log-{ds}.parquet") for ds in DATA}
  above = pd.concat(log).query("growth < -1e-9 and fall > half")
  pairs = above.drop_duplicates(["underlying", "day", "T0", "T1"])
  put("FallsAbove", len(pairs))
  says(
    {*above.fit} <= {SECOND}
    and {*above.underlying} <= {"SPX"}
    and (above.fall < 1.1 * above.half).all(),
    "supplement: the falls above half the spread are on the S&P 500 with raw "
    "SVI, and slightly above it",
  )
  largest = []
  for name, end in (("falls", ""), (FALLS, "Second")):
    t = pd.read_csv(root / f"rules-log/{name}.csv").set_index("design")
    if not end:
      stocks = t[t.data == "stocks"].iloc[0]
    t = t[t.data.isin(DATA)]
    every, few = t.loc[["all"]], t.loc[["cycle", *SPARSE]]
    put(f"FallsMedian{end}", up(100 * every["median"].max(), 2), 2)
    put(f"FallsFewMedian{end}", up(100 * few["median"].max()))
    says(
      few["median"].min() > every["median"].max(),
      f"supplement: the median fall is larger where few expiries are kept "
      f"({name})",
    )
    largest.append(t["max"].max())
    put(f"FallsLargest{end}", 100 * largest[-1])
    notes.append(
      f"largest fall over the chains {', '.join(sorted({*t.index}))}, {name}: "
      + ", ".join(
        f"{r.data} {i}" for i, r in t[t["max"].eq(largest[-1])].iterrows()
      )
    )
    pct(f"FallsShareIndex{end}", every.fail.sum() / every.pairs.sum(), digits=1)
  put("FallsMost", 100 * max(largest))
  put("FallsStock", 100 * stocks["max"])
  put("FallsStockMedian", 100 * stocks["median"])


def cycle_choices(root):
  """Supplement: the gain over equal strike with other choices, on the cycle
  and on the sparse chains."""
  t = pd.read_csv(root / "rules-report" / "robust.csv", dtype={"case": str})
  t = t.set_index(["design", "case", "data"]).sort_index()

  def one(level):
    ends = {
      f"{level}{x}": f"change{x}" for x in ("", "_lo95", "_hi95")
    }  # the names of `interval`
    part = t.rename(columns=ends).loc["cycle"]
    for k, label in CASES.items():
      yield row(label, *(interval(part.loc[(k, ds)]) for ds in DATA))

  tables["robust-cycle"] = panels(one, len(DATA) + 1)
  says(
    (t.loc[[*SPARSE], "own_hi95"] < 0).all(),
    "supplement: observed, the rays are closer on the sparse chains with "
    "every choice",
  )


def local(root):
  """4.2 and the discussion: how close the local volatility of a sparse chain
  comes to that of the full chain."""
  t = report(root, "local_rules", ["level", "data", "design"])
  for level, end in LEVELS.items():
    v = t.loc[level]
    for name, chains in (("Cycle", ["cycle"]), ("Sparse", [*SPARSE])):
      c = -v.loc[([*DATA], chains), "change"]
      span(f"Local{name}", c, end)
      says(c.min() > 0, f"4.2: rays are closer to the local volatility ({end})")
  for name, r in (("Strike", EQUAL), ("Rays", OURS)):
    put(f"LocalPoints{name}TwoObs", 100 * t.loc[("own", SPX, "thin-0.4"), r])
  # with raw SVI, whose errors the reports do not have
  change = {}
  for ds in DATA:
    v = rr.sizes(rr.load_local(root, ds))
    v = v[(v.fit == SECOND) & v.design.isin(["cycle", *SPARSE])]
    for d, part in v.groupby("design"):
      for level, value in rr.LEVELS.items():
        change[level, ds, d] = rr.compare(part, value=value)
  notes.append(
    "local volatility with raw SVI, change to rays: "
    + "; ".join(f"{' '.join(k)} {interval(c, 1)}" for k, c in change.items())
  )
  own, line = (
    {k[1:]: -c["change"] for k, c in change.items() if k[0] == level}
    for level in ("own", "linear")
  )
  span("LocalSvi", own.values(), "Obs")
  says(min(own.values()) > 0, "4.2: raw SVI, rays are closer, observed")
  best = max(line, key=line.get)
  pct("LocalSviBestInt", line.pop(best))
  put("LocalSviWithinInt", up(100 * max(map(abs, line.values()))))
  says(
    best == (RUT, "thin-0.8"),
    f"4.2: raw SVI, interpolated, where rays gain most ({best})",
  )


def by_maturity(x, skew, e):
  """The rows of tab:maturity: the exponent with its standard error, and for
  both sparse chains the errors of the skew and of the prices, for each index
  by class of maturity. The smaller one of two errors is in bold."""
  at = pd.MultiIndex.from_product([DATA, rr.MATURITY[1]])

  def pair(labels, t, digits):
    t = t.reindex(at)
    best = t.min(axis=1)
    for r, label in zip((EQUAL, OURS), labels, strict=True):
      xs = [cell(v, digits, v == b) for v, b in zip(t[r], best)]
      yield row(label, RULE_NAMES[r], *xs)

  x = x.reindex(at)
  yield row(r"exponent $\gamma$", "", *(cell(v, 2) for v in x.g))
  yield row("", "", *(f"({cell(v, 2)})" for v in x.se))
  for d in SPARSE:
    yield r"\addlinespace"
    head = rf"\emph{{Kept expiries spaced by a factor {CHAIN[d]}}}"
    yield rf"\multicolumn{{{len(at) + 2}}}{{@{{}}l}}{{{head}}}\\"
    t = skew.xs(d, level="design")[[f"{r}_size" for r in (EQUAL, OURS)]]
    yield from pair((r"skew (\%)", ""), t.set_axis([EQUAL, OURS], axis=1), 1)
    for level, name in LEVEL_NAMES.items():
      t = e.loc[level].xs(d, level="design")
      yield from pair(("prices,", name), t[[EQUAL, OURS]], 3)


def maturities(root):
  """tab:maturity, and the numbers by maturity in 4.3, 4.6 and the
  supplement."""
  classes = rr.MATURITY[1]
  x = report(root, "exponents", ["data", "maturity"])
  e = report(root, "maturity", ["level", "data", "design", "maturity"])
  skew = report(root, "skew", ["data", "design", "maturity"])
  tables["maturity"] = [*by_maturity(x, skew, e)]
  for name, c in (("Short", classes[0]), ("Long", classes[-1])):
    g = [x.g[ds, c] for ds in DATA]
    put(f"Gamma{name}Lo", min(g), 1)
    put(f"Gamma{name}Hi", max(g), 1)
  each = x.g.unstack()[classes]
  says(
    (each.diff(axis=1).iloc[:, 1:] < 0).all(axis=None),
    "4.3: the exponent falls with the maturity on every index",
  )
  put("GammaRutMonth", x.g[RUT, classes[1]], 2)
  # the classes in which the rule that the exponent favors, rays below 3/2 and
  # equal strike above, is the farther one on a sparse chain
  own = e.loc["own"].loc[([*DATA], [*SPARSE]), :]
  change = (own[OURS] / own[EQUAL] - 1).unstack("design")
  below = x.g.loc[change.index] < rr.EVEN
  lost = change.gt(0).where(below, change.lt(0))
  bad = {*lost.index[lost.any(axis=1)]}
  put("GammaWrong", len(bad))
  notes.append(
    "the exponent favors the farther rule: "
    + "; ".join(
      f"{' '.join(k)} (exponent {x.g[k]:.2f}, change to rays "
      + ", ".join(f"{100 * v:+.1f}%" for v in change.loc[k])
      + ")"
      for k in sorted(bad)
    )
  )
  says(
    bad == {(SPX, classes[0]), (RUT, classes[1])}
    and lost.loc[(RUT, classes[1])].all()
    and len(change) == 12,
    f"4.3 and supplement: where the exponent is wrong ({named(bad)})",
  )
  says(
    {k for k in x.index if k[0] in DATA and abs(x.g[k] - rr.EVEN) < x.se[k] * 2}
    >= {(RUT, classes[1])},
    "4.3: the exponent of the Russell 2000 between 14 and 60 days is within "
    "two standard errors of 3/2",
  )
  far = change.drop(index=classes[0], level="maturity")
  says(
    (far < 0).all(axis=None), "4.3: observed, rays are closer beyond 14 days"
  )
  size = skew.loc[([*DATA], [*SPARSE], classes[1:]), :]
  says(
    (size[f"{OURS}_size"] < size[f"{EQUAL}_size"]).all(),
    "4.3: the skew of rays has the smaller error beyond two weeks",
  )
  long = own.loc[(slice(None), slice(None), classes[2:]), :]
  span("Long", 1 - long[OURS] / long[EQUAL], "Obs")
  # the hidden expiries of the sparse chains whose skew the tables leave out
  t = skew.reset_index()
  t = t[t.design.isin(SPARSE)].groupby("data")[["expiries", "without"]].sum()
  for ds, name in KEY.items():
    put(f"SkewNone{name}", t.without[ds])
    put(f"SkewAll{name}", t.loc[ds].sum())
  line = report(root, "lines", ["data", "maturity"])
  line = line.xs("beyond 14d", level="maturity").loc[[*DATA]]
  for name, v in (("Rays", line[OURS]), ("Strike", line[EQUAL])):
    put(f"Line{name}Lo", v.min(), 1)
    put(f"Line{name}Hi", v.max(), 1)
  for ds in (NDX, RUT):
    pct(f"LineDays{KEY[ds]}", line.closer[ds])
  within_two_weeks(e.xs(classes[0], level="maturity"))


def within_two_weeks(e):
  """4.6: the errors within two weeks on the cycle and the sparse chains."""
  for level, end in LEVELS.items():
    few = e.loc[level].loc[([*DATA], ["cycle", *SPARSE]), :]
    change = few[OURS] / few[EQUAL] - 1
    pct(f"ShortBest{end}", -change.min())
    pct(f"ShortWorst{end}", change.max())
    others = few[["quantiles", SQUARE]].div(few[OURS], axis=0) - 1
    most = others.abs().max(axis=None)
    pct(f"ShortOthers{end}", math.ceil(100 * most) / 100)
    if level == "own":
      pct(f"ShortProb{end}", -others.quantiles.min())
      says(
        others.quantiles.max() < 0 < others[SQUARE].min(),
        "4.6: observed, equal probability is closer than rays within two "
        "weeks, and averages of V^2 are farther",
      )


def stock_levels(root):
  """tab:stock-levels, tab:stock-local and what the texts say on them."""
  f = pd.read_csv(root / "stocks" / "levels.csv")
  f = f.set_index(["fit", "level", "window", "design"]).sort_index().loc[MAIN]
  names = {
    ("before", "next"): ("Before results", "second hidden"),
    ("before", "ends"): ("", "first and last kept"),
    ("before", "monthly"): ("", "monthly kept"),
    ("ordinary", "next"): ("Ordinary days", "second hidden"),
    ("ordinary", "ends"): ("", "first and last kept"),
    ("ordinary", "monthly"): ("", "monthly kept"),
  }
  lines = []
  for at, start in names.items():
    if start[0] and lines:
      lines.append(r"\addlinespace[2pt]")
    each = [f.loc[(level, *at)] for level in LEVELS]
    says(
      all(r.change < 0 for r in each),
      f"4.6: rays are closer than equal strike in every row {at}",
    )
    cells = [(cell(r.base), cell(r[OURS]), interval(r)) for r in each]
    lines.append(row(*start, *cells[0], *cells[1]))
  tables["stocks-levels"] = lines
  reach = [f.loc[("linear", "before", d)].change_hi95 for _, d in [*names][:3]]
  says(
    max(reach) < 0,
    f"4.6: before announcements no interval contains zero ({reach})",
  )
  c = f.loc[("linear", "before", "across")]
  pct("AcrossInt", c.change)  # farther
  pct("AcrossLowInt", c.change_lo95, sign=True)
  pct("AcrossHighInt", c.change_hi95, sign=True)
  both = c.base, c[OURS]
  put("AcrossSizeInt", c[OURS])
  says(
    max(abs(v - round(c[OURS])) for v in both) < 0.15,
    f"4.6: both errors with the event in between ({both})",
  )
  c = f.loc[("own", "before", "across")]
  pct("AcrossObs", -c.change)
  says(c.change_hi95 < 0, "4.6: observed, closer with the event in between")
  # the local volatility, against that of the smiles of all expiries
  f = pd.read_csv(root / "stocks" / "local.csv")
  f = f.set_index(["fit", "level", "window"]).sort_index()
  tables["stocks-local"] = [
    row(
      name,
      *(
        x
        for window in ("before", "ordinary")
        for r in (f.loc[(MAIN, level, window)],)
        for x in (cell(r.base, 2), cell(r[OURS], 2), interval(r))
      ),
    )
    for level, name in LEVEL_NAMES.items()
  ]
  most = f.change.abs().groupby("fit").max()
  pct("LocalStockMost", math.ceil(100 * most[[MAIN, SECOND]].max()) / 100)


def single_stocks(root):
  """4.6 and the supplement: the gains with the observed volatility at the
  money, and those with the interpolated one without Tesla."""
  x = pd.read_parquet(root / "stocks" / "errors.parquet")
  g = pd.read_parquet(root / "stocks" / "gaps.parquet")
  for fit, end in ((MAIN, ""), (SECOND, "Second")):
    put(f"ReachStock{end}", up(g[g.fit == fit].reach_quoted.max(), 1), 1)
  most = max(g.reach_quoted.max(), float(numbers["ReachIndex"]))
  put("ReachMost", up(most))
  says(most < int(numbers["ReachMost"]), "1: V^2 - k V V' is less than this")
  says(
    g.ok_quoted.all(), "2.2: all pairs of stock smiles satisfy the condition"
  )
  says(
    not (g[f"inner_{OURS}"] < -1e-9).any(),
    "4.5: averages along rays add no arbitrage on the stocks",
  )
  second = {
    name: st.compare(x[(x.fit == SECOND) & (x.window == w) & (x.design == d)])
    for (w, d), name in STOCKS.items()
  }
  for name, c in second.items():
    pct(f"{name}Second", -c["change"])
    says(
      (c["change_hi95"] < 0) == (name != "BeforeNext"),
      f"supplement: with raw SVI gains except for one design ({name})",
    )
  says(
    second["BeforeNext"]["change"] > 0,
    "4.6 and supplement: with raw SVI no gain before announcements if the "
    "second expiry is hidden",
  )
  rest = x[(x.fit == SECOND) & (x.symbol != "TSLA") & (x.window == "before")]
  rest = {d: st.compare(rest[rest.design == d]) for d in ("next", "ends")}
  pct("BeforeNextRestSecond", rest["next"]["change"])  # farther
  notes.append(
    "stocks before announcements with raw SVI and without Tesla: "
    + "; ".join(f"{d} {interval(c, 1)}" for d, c in rest.items())
  )
  says(
    rest["next"]["change_lo95"] > 0
    and rest["ends"]["change_lo95"] < 0 < rest["ends"]["change_hi95"],
    "4.6 and supplement: with raw SVI and without Tesla no gain before "
    "announcements",
  )
  x = x[x.fit == MAIN]
  put("StockAnn", x.announcement.nunique())
  put("StockNames", x.symbol.nunique())
  for w, name in (("before", "Before"), ("ordinary", "Ordinary")):
    t = x[(x.window == w) & (x.design == "next")]
    put(f"Stock{name}", len(t.drop_duplicates(["announcement", "day"])))
  others, squares = [], []
  for (w, d), name in STOCKS.items():
    t = x[(x.window == w) & (x.design == d)]
    pct(f"{name}Obs", -st.compare(t).get("change", math.nan))
    rest = st.compare(t[t.symbol != "TSLA"])
    pct(f"{name}Rest", -rest.get("change", math.nan))
    if w == "before":
      day = st.daily(t)
      e = {r: day[r].mean() for r in (SQUARE, "normal", "quantiles")}
      e = {r: 1 - v / day[OURS].mean() for r, v in e.items()}
      others.append(e["quantiles"])
      squares.append(e[SQUARE])
      notes.append(
        f"stocks {name}: other rules that exclude arbitrage, from rays: "
        + ", ".join(f"{r} {-100 * v:+.1f}%" for r, v in e.items())
      )
  span("BeforeProb", others)
  span("BeforeSquare", squares)
  says(min(squares) > 0, "4.6: V^2 along rays is closer before announcements")
  rest = x[(x.window == "before") & (x.symbol != "TSLA")]
  rest = [
    -st.compare(rest[rest.design == d], value="err")["change"]
    for d in ("next", "ends", "monthly")
  ]
  span("InterpolatedRest", rest)
  before = x[x.window == "before"]
  span(
    "Interpolated",
    [
      -st.compare(before[before.design == d], value="err")["change"]
      for d in ("next", "ends", "monthly")
    ],
  )
  stock_levels(root)
  tables["stocks-monthly"] = monthly_stocks(root)


def monthly_stocks(root):
  """Supplement: the rows of the table on single stocks, as rules_tex.stocks has
  them, for the monthly expiries."""
  t = pd.read_csv(root / "stocks" / "rules.csv")
  t = t[(t.design == "monthly") & (t.against == "strike")]
  t = t.set_index(["window", "fit"])
  for window, name in (
    ("before", "Before results"),
    ("ordinary", "Ordinary days"),
  ):
    cells = []
    for fit in (MAIN, f"{MAIN}-otm"):
      r = t.loc[(window, fit)]
      cells += [cell(r.base), cell(r.rays), interval(r)]
    n = t.loc[(window, MAIN), "snapshots"]
    yield row(name, "monthly kept", f"{n:,.0f}", *cells)


def white_on_stocks(root):
  """4.6: the pairs of smiles of single stocks on which the total variance of
  White's rule falls between quoted strikes (rules_log.py)."""
  w = pd.read_csv(root / "rules-log/stocks_windows.csv").set_index("window")
  windows = {"before": "Before", "ordinary": "Ordinary"}
  at = ["symbol", "day", "T0", "T1"]
  log = pd.read_parquet(root / "rules-log-stocks.parquet")
  falls = {}
  for fit, end in ((MAIN, ""), (SECOND, "Second")):
    g = log[log.fit == fit].sort_values("growth").drop_duplicates(at)
    falls[fit] = g.assign(bad=g.growth < -1e-9)
    bad = g[falls[fit].bad]
    put(f"WhiteStockAboveHalf{end}", (bad.fall > bad.half).sum())
    put(f"WhiteStockForced{end}", (bad.forced > 0).sum())
  put("WhiteStockHalf", falls[MAIN].query("bad").half.notna().sum())
  pct("WhiteStockSecond", falls[SECOND].bad.mean())
  later = falls[SECOND].groupby("window").bad.mean()
  for window, name in windows.items():
    pct(f"WhiteStockSecond{name}", later[window])
  side = pd.read_csv(root / "rules-log/stocks_sides.csv")
  side = side.groupby("side")[["fail", "otm", "both"]].sum()
  put("WhiteStockBelow", side.fail["below"])
  put("WhiteStockBelowOtm", side.otm["below"])
  put("WhiteStockBelowBoth", side.both["below"])
  put("WhiteStockAbove", side.otm["above"])
  put("WhiteStockAboveBoth", side.both["above"])
  put("WhiteStockFail", w.fail.sum())
  put("WhiteStockFailBefore", w.fail["before"])
  pct("WhiteStockShare", w.fail.sum() / w.pairs.sum())
  share = w.fail / w.pairs
  for window, name in windows.items():
    pct(f"WhiteStock{name}", share[window])
  says(
    later["before"] > 1.5 * later["ordinary"]
    and 0 <= share["before"] - share["ordinary"] < 0.02,
    "supplement: with raw SVI White's rule fails more often before "
    "announcements, and with CVI there is little difference",
  )


def rest_of_stocks(root):
  """The supplement's section on single stocks: numbers on the other rules, and
  the chains and closes that the errors leave out."""
  otm = f"{MAIN}-otm"
  # the error of another rule over that of rays, minus one, on the closes that
  # both price
  v = pd.read_csv(root / "stocks" / "rules.csv")
  v = v.set_index(["fit", "window", "design", "against"]).sort_index()
  c = v.base / v.rays - 1
  three = [SQUARE, "quantiles", "normal"]

  def over(fit, window, designs, rules):
    return [c[fit, window, d, r] for d in designs for r in rules]

  few = ["next", "ends"]
  span("OtherSquare", [-x for x in over(MAIN, "before", few, three[:1])])
  pct("OtherBeforeMost", max(map(abs, over(MAIN, "before", few, three[1:]))))
  last = over(MAIN, "before", ["monthly"], three[1:])
  pct("OtherMonthlyMost", max(map(abs, last)))
  near = v.loc[
    [
      (MAIN, "before", d, r)
      for d in ("next", "ends", "monthly")
      for r in three[1:]
    ]
  ]
  zero = (near.change_lo95 < 0) & (near.change_hi95 > 0)
  at = near.index.get_level_values("design")
  says(
    (zero == (at != "next")).all()
    and max(over(MAIN, "before", few, three[1:])) < 0
    and min(last) > 0,
    "supplement: before announcements two other rules are closer than ours, "
    "significantly if the second expiry is hidden, but not if the monthly "
    "expiries are kept",
  )
  span("OtherOrdinary", over(MAIN, "ordinary", ["ends"], three[1:]))
  says(
    max(over(otm, "before", few, three[:1])) < 0
    and min(
      over(otm, "before", few, three[1:])
      + over(otm, "before", ["monthly"], three)
    )
    > 0,
    "supplement: with the options out of the money only V^2 along rays is "
    "better, but not if the monthly expiries are kept",
  )
  ratio = [
    (1 + c[fit, "before", "across", "strike-event"])
    / (1 + c[fit, "before", "across", "strike"])
    for fit in (MAIN, otm)
  ]
  put("WithoutEventLo", min(ratio), 1)
  put("WithoutEventHi", max(ratio), 1)
  n = v.xs("strike", level="against").snapshots.unstack("fit")
  put("ClosesApart", (n[MAIN] - n[otm]).abs().max())
  # calls without a volatility, and closes without a price
  f = pd.read_parquet(root / "stocks" / "fits.parquet")
  says(f.ok.all(), "4.6 and supplement: every fit on the stocks has a solution")
  f = pd.read_parquet(root / "stocks" / "chains.parquet")
  f = f[f.options == "calls"]
  put("StockCalls", (f.quotes + f.dropped).sum() / 1e6, 2)
  put("StockCallsNone", f.dropped.sum())
  x = pd.read_parquet(
    root / "stocks" / "errors.parquet",
    columns=["symbol", "day", "window", "design", "fit", "rule", "own"],
    filters=[
      ("fit", "in", [MAIN, SECOND]),
      ("design", "in", ["next", "ends", "across"]),
    ],
  )
  x = x[x.own.isna()].drop(columns="own").drop_duplicates()
  lost = x.groupby("rule").size()
  names = {
    "normal": "Normal",
    "diffusion": "Local",
    "bass": "Bass",
    "implicit": "Step",
    "blend": "Call",
    "quantiles": "Prob",
  }
  for r, name in names.items():
    put(f"ClosesNone{name}", lost.get(r, 0))
  says(
    {*lost.index} <= {*names},
    f"supplement: only six rules have closes without a price ({dict(lost)})",
  )


def without_a_price(root):
  """The supplement: the hidden expiries at which the Bass martingale gives no
  price, and the points without a local volatility."""
  few = ["cycle-1", "cycle-2", "cycle-3", "monthlies", *SPARSE]
  lost, total = {}, 0
  for ds in DATA:
    x = pd.read_parquet(
      root / f"rules-{ds}" / "errors.parquet",
      columns=["snapshot", "design", "e", "T", "own"],
      filters=[
        ("fit", "==", MAIN),
        ("rule", "==", "bass"),
        ("design", "in", few),
      ],
    )
    x = x[365 * x["T"] > rr.SHORT]
    x = x.assign(none=x.own.isna())
    x = x.groupby(["design", "snapshot", "e"], observed=True).none.any()
    lost[ds] = x.sum()
    total += len(x)
    put(f"BassNone{KEY[ds]}", lost[ds])
  put("BassNoneAll", sum(lost.values()))
  put("Hidden", total)
  at = ["snapshot", "fit", "design", "e", "z"]
  points, every, chains = 0, 0, {}
  for ds in DATA:
    v = pd.read_parquet(
      root / f"rules-local-{ds}.parquet",
      columns=[*at, "rule", "full", *rr.LEVELS.values()],
      filters=[("rule", "in", [OURS, EQUAL])],
    )
    one = v.drop_duplicates(at)
    points += one.full.notna().groupby(one.fit).sum()
    every += (one.full.abs() < 1e-9).groupby(one.fit).sum()
    for value in rr.LEVELS.values():  # `full` plus the error is that of a rule
      zero = (v.full + v[value]).abs() < 1e-9
      n = zero.groupby([v.fit, v.rule]).sum().unstack()
      chains[value] = chains.get(value, 0) + n
  chains = pd.concat(chains, axis=1)
  notes.append(
    f"points without a local volatility: {every.to_dict()} of "
    f"{points.to_dict()}, on the sparse chains {chains.to_dict('index')}"
  )
  says(points.nunique() == 1, "supplement: as many points with either fit")
  put("LocalPoints", points[MAIN])
  for fit, end in ((MAIN, ""), (SECOND, "Second")):
    put(f"LocalNone{end}", every[fit])
    put(f"LocalNoneFew{end}", chains.loc[fit].max())


def errors_of_the_skew(root):
  """4.3: the mean size of the relative error of the skew on the chain with the
  factor 5 beyond two weeks, along rays and at equal strike, with either
  volatility at the money, on each index: the least and the greatest."""
  size = {}
  for ds in DATA:
    run = root / f"rules-{ds}"
    x = pd.read_parquet(
      run / "errors.parquet",
      columns=["snapshot", "T", "T0", "T1"],
      filters=[
        ("fit", "==", MAIN),
        ("rule", "==", OURS),
        ("design", "==", "thin-0.8"),
      ],
    )
    x = x[365 * x["T"] > rr.SHORT].drop_duplicates(["snapshot", "T"])
    s = pd.read_parquet(run / "smiles.parquet")
    e = rr.skew_errors(x, s[s.design == "all"])
    size[ds] = e[[f"{r}_{v}" for r in (OURS, EQUAL) for v in LEVELS]]
    size[ds] = size[ds].abs().mean()
    notes.append(f"error of the skew, {ds}: {size[ds].round(2).to_dict()}")
  size = pd.DataFrame(size)
  for r, name in ((OURS, "Rays"), (EQUAL, "Strike")):
    for level, end in LEVELS.items():
      put(f"Skew{name}Lo{end}", size.loc[f"{r}_{level}"].min(), 1)
      put(f"Skew{name}Hi{end}", size.loc[f"{r}_{level}"].max(), 1)


def products(root):
  """The discussion and tab:money: rules_money.py on the S&P 500, all rules with
  the interpolated volatility at the money."""
  every = pd.read_csv(root / MONEY).set_index("data").loc[[SPX]]
  every = every.set_index(["design", "product", "z"])
  t = every.loc["thin-0.4"]
  # in basis points of volatility
  put("HalfSpread", 100 * t.loc[("forward", 0), "half"])
  put("SwapHalf", 100 * t.loc[("variance", 0), "half"])
  put("Swap", 100 * t.loc[("variance", 0), "size"])
  # the hidden expiries at which one of the rules has no price for the call
  # that starts there, as its surface has no local volatility somewhere
  for d, name in (("one-out", "Full"), ("thin-0.4", "Two")):
    r = every.loc[(d, "forward", 0)]
    pct(f"ForwardNone{name}", r.none / r.n)
  says(
    not every.loc[(slice(None), ["digital", "variance"]), "none"].any(),
    "supplement: every rule has a price for the products that pay at one date",
  )
  v = every["size"].unstack("design").loc[["forward", "local"]]
  v = (v["thin-0.4"] / v["one-out"]).dropna()
  put("ProductsLo", v.min())
  put("ProductsHi", v.max())
  put("Digital", up(t.loc["digital"]["size"].max(), 1), 1)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("results", type=lambda x: Path(x).expanduser().resolve())
  p.add_argument("--out", type=Path, default=PAPER, help="default: docs/paper")
  p.add_argument(
    "--draft", action="store_true", help="print ?? for undefined macros"
  )
  a = p.parse_args()
  root, copied = a.results, ROWS - {*OWN}
  if not root.is_dir():
    sys.exit(f"no folder {root}")
  files = needed(copied)
  if lost := missing(root, files):
    sys.exit("\n  ".join([f"{root} is not a complete run. It lacks", *lost]))
  E = every_day(root)
  gaps = {
    ds: rr.finer(
      pd.read_parquet(root / f"rules-{ds}" / "gaps.parquet"),
      root / f"rules-log-{ds}.parquet",
    )
    for ds in DATA
  }
  tables["samples"] = samples(root)
  comparisons(E)
  intervals_and_tests(E, write_errors(E))
  dependence(E)
  with_svi(root, E)
  in_volatility(root)
  greater(root)
  violations(gaps)
  surfaces(gaps)
  condition(root)
  falls(root)
  errors_of_the_skew(root)
  maturities(root)
  cycle_choices(root)
  local(root)
  single_stocks(root)
  rest_of_stocks(root)
  white_on_stocks(root)
  without_a_price(root)
  products(root)
  assert {*tables} == {*OWN}
  text = {name: "\n".join(lines) + "\n" for name, lines in tables.items()}
  for name in copied:
    rows = (root / "tables" / f"{name}.tex").read_text()
    # A rule that the paper does not have, and another name of a chain.
    skip = RULE_NAMES["rays-log"]
    rows = "\n".join(x for x in rows.split("\n") if skip not in x)
    rows = rows.replace("nothing hidden", "all expiries")
    text[name] = rows
  if lost := sorted(MACROS - {*numbers}):
    lack = f"used in the text, but not defined here: {', '.join(lost)}"
    if not a.draft:
      sys.exit(lack)
    wrong.append(lack)
    numbers.update(dict.fromkeys(lost, "??"))

  head, out = header(root, files) + "\n", a.out / "tables"
  out.mkdir(parents=True, exist_ok=True)
  for path in out.glob("*.tex"):
    if path.stem not in ROWS:
      path.unlink()
  for name in ROWS:
    (out / f"{name}.tex").write_text(head + text[name])
  lines = [f"% {note}" for note in notes]
  lines += [
    rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in numbers.items() if k in MACROS
  ]
  (a.out / "numbers.tex").write_text(head + "\n".join(lines) + "\n")

  print(head + f"evaluation code in {Path(rr.__file__).parents[2]}")
  print(f"{len(MACROS)} macros and {len(ROWS)} tables written to {a.out}")
  rest = [k for k in numbers if k not in MACROS]
  print(f"{len(rest)} macros that the text does not use:", *rest)
  print("tables that it does not use:", ", ".join({*OWN} - ROWS) or "none")
  if wrong:
    print("\n  ".join(["the text and the numbers disagree:", *wrong]))
    sys.exit(3)


if __name__ == "__main__":
  main()
