"""Every number of Sections 4 to 6 of the article, and the rows of its tables.

  make paper-numbers RESULTS=DIR
  python -B docs/paper/numbers/make_numbers.py RESULTS [--out DIR] [--draft]

It needs the evaluation code, experiments.benchmark, on the path. RESULTS is a
folder of reports.py: links to the runs that combine.py has put together, with
one data set for each index, spx, ndx and rut, and one for the single stocks, to
the products in rules-money-spx.csv and to the statistics of smiles.py in
smiles-DATASET.csv, and the reports on them. The program names what is missing
and stops. The errors, the means over days and the bootstrap by blocks of weeks
are those of rules_report.py.

It reads the article and the supplement and writes what they use: numbers.tex,
with one macro for each number, and tables/NAME.tex for each \\rows{NAME}. The
rows are its own (OWN) or a copy from RESULTS/tables, and other files in tables/
are removed. The first line of every file has a hash of the results and the
commit of the evaluation code (`header`); checks/headers.py compares these
lines. A macro that the text uses and that is not defined here is an error, but
with --draft it is printed as "??". Those that the text does not use are listed.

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
from scipy.interpolate import (
  Akima1DInterpolator,
  CubicSpline,
  PchipInterpolator,
)

try:
  from experiments.benchmark import rules_report as rr
  from experiments.benchmark import stocks as st
  from experiments.benchmark.rules_run import MAIN, SECOND
  from experiments.benchmark.splits import between
except ImportError as error:
  sys.exit(
    f"no evaluation code ({error}): put the folder src with "
    "experiments/benchmark/rules_report.py on PYTHONPATH"
  )

PAPER = Path(__file__).resolve().parents[1]
DAYS = f"days_{MAIN}"  # the errors by day with the main fit (`market`)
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
  "one-out": "Full",
  "cycle": "Cycle",
  "thin-0.4": "Two",
  "thin-0.8": "Five",
}
SPARSE = ("thin-0.4", "thin-0.8")
CLOSE = ["symbol", "announcement", "day", "design"]
WHITE = "white"
# The averages of V^2 along rays, next to those of V in Tables 2, 4 and 5, and
# the other rules that exclude arbitrage.
SQUARE = "rays-variance"
# The complete rules, whatever the level of the main tables is: both with the
# total variance at the money that is linear in time, as in the usual rule, and
# both with the power of time.
LINEAR = {"rays": "rays-linear", SQUARE: "rays-variance-linear"}
POWER = {"rays": "rays-power", SQUARE: "rays-variance-power"}
COMPLETE = "usual-linear"
PUBLISHED = ("quantiles", "diffusion", "implicit", "bass", "blend")
FREE = ("rays", SQUARE, "normal", *PUBLISHED)
LOOSE = ("usual", "strike", WHITE, "d1", "d2", "shape")
COST = ("d1", "d2", WHITE)  # in the article, the others in the supplement
# The rules that the article tests against ours, and the level of the test.
TESTED = {
  "usual": "Usual",
  "strike": "Strike",
  "quantiles": "Prob",
  "diffusion": "Local",
  "implicit": "Step",
  "bass": "Bass",
  "blend": "Call",
  "d1": "One",
  "d2": "Two",
  WHITE: "White",
  SQUARE: "Square",
  "normal": "Normal",
}
SIZE = 0.05
GAP = r"\phantom{$^*$}"  # as wide as an asterisk
RULES = {*FREE, *LOOSE} - {"usual"}  # `usual` is `strike` with another level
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
CHECKED = ("rays", "strike", WHITE, "d1", "d2", "shape")
COLS = [
  "snapshot",
  "day",
  "underlying",
  "clock",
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
  "power_level",
  "own_level",
]
# Averages along rays against V^2 at equal strike: both with the levels of the
# main tables (rules_report.LEVEL and USUAL), with the same level, with the
# hidden expiry's own, with the linear one, and with the levels of the main
# tables by the distance to the mid.
PAIRS = {
  "usual": dict(value=rr.VALUE, against=rr.USUAL_VALUE),
  "same": dict(value=rr.VALUE),
  "own": dict(value="own"),
  "linear": dict(value="err"),
  "mid": dict(value=f"mid_{rr.VALUE}", against=f"mid_{rr.USUAL_VALUE}"),
}
STOCKS = {
  ("before", "next"): "BeforeNext",
  ("before", "ends"): "BeforeEnds",
  ("ordinary", "next"): "OrdinaryNext",
  ("ordinary", "ends"): "OrdinaryEnds",
}
# The tables that this program computes.
OWN = (
  "samples",
  "atm",
  "usual",
  "complete",
  "free",
  "variants",
  "cost",
  "changes",
  "usual-second",
  "linear",
  "loose",
  "loose-second",
  "surfaces",
  "surfaces-second",
  "stocks-monthly",
  "stocks-local",
  "maturity",
  "intervals",
  "rules-full",
  "stocks-levels",
  "tested",
  "robust-cycle",
)
# The reports, and the data sets that are read from them.
FALLS = f"falls_{SECOND}"
STOCK_FALLS = ("stocks_windows", "stocks_sides")
REPORTS = [
  f"rules-report/{name}.csv"
  for name in (
    "sample",
    "exponents",
    "local_rules",
    "tested",
    "tested_days",
    "robust",
    "main_maturity",
    "main_far",
    "skew",
    "levels_inside",
  )
] + ["rules-log/condition.csv"]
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


def span(name, values, **k):
  """The least and the largest of some shares or changes, in percent."""
  v = pd.Series([*values])
  pct(name + "Lo", v.min(), **k)
  pct(name + "Hi", v.max(), **k)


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
    f"rules-money-{SPX}.csv",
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


def load(root, ds, fit=MAIN):
  """The errors (main clock) and the smiles of a data set with one fit."""
  d, f = root / f"rules-{ds}", [("fit", "=", fit)]
  s = pq.read_table(d / "smiles.parquet", filters=f).to_pandas()
  s = s[s.clock == rr.main_clock(s)]
  f += [("clock", "=", rr.main_clock(s)), ("rule", "in", RULES)]
  x = pq.read_table(d / "errors.parquet", columns=COLS, filters=f).to_pandas()
  x = rr.cycles(x)
  for t in (x, s):
    t["maturity"] = pd.cut(
      t["T"] * 365, *rr.MATURITY[:1], labels=rr.MATURITY[1]
    )
  x["beyond"] = x["T"] * 365 > rr.SHORT
  return x, s


def far(x):
  """Mean errors beyond two weeks by design and rule, and the same for points of
  volatility. `usual` and `usual-rays` average V^2 with the level of the usual
  rule, at equal strike and along rays."""
  out = []
  for unit in ("", "vol_"):
    parts = {}
    for design, g in x[x.beyond].groupby("design", observed=True):
      p, e = (rr.daily(g, unit + v) for v in (rr.VALUE, rr.USUAL_VALUE))
      parts[design] = p.mean().rename({}).to_dict() | {
        "usual": e["strike"].mean(),
        "usual-rays": e[SQUARE].mean(),
      }
    out.append(pd.DataFrame(parts).T)
  return out


def by_day(x):
  """The errors of the rules on each day, beyond two weeks: a table for each
  chain of tab:loose, with the usual rule as the column `usual`. The columns
  COMPLETE, LINEAR and POWER have the levels that their names say."""
  parts = (
    (rr.VALUE, {r: r for r in RULES}),
    (rr.USUAL_VALUE, {"strike": "usual"}),
    ("err", {"strike": COMPLETE} | LINEAR),
    ("power", POWER),
  )
  return {
    design: pd.concat(
      [
        rr.daily(g, v).filter([*names]).rename(columns=names)
        for v, names in parts
      ],
      axis=1,
    )
    for design, g in x[x.beyond].groupby("design", observed=True)
    if design in CHAIN
  }


def second_fit(root, ds):
  return by_day(load(root, ds, SECOND)[0])


def level(x):
  """Mean size of the error of the volatility at the money, in percent, at the
  hidden expiries within and beyond two weeks."""
  one = x[x.rule == rr.RULE].drop_duplicates(["snapshot", "part", "e"])
  t = one.assign(
    linear=50 * np.log(one.level / one.own_level).abs(),
    power=50 * np.log(one.power_level / one.own_level).abs(),
  )
  return t.groupby(["design", "beyond"])[["linear", "power"]].mean()


def market(root, ds):
  """All that the text and the tables need of one market."""
  x, s = load(root, ds)
  days = pd.read_csv(root / "rules-report/sample.csv").set_index("data").days
  if x.day.nunique() != days[ds]:
    sys.exit(f"rules-report/ is of another run than rules-{ds}/: other days")
  out = dict(days=days[ds], expiries=s.groupby("snapshot").size().mean())
  out["err"], out["vol"] = far(x)
  out[DAYS] = by_day(x)
  pairs = {}
  for design, t in x[x.beyond].groupby("design", observed=True):
    for k, v in PAIRS.items():
      pairs[design, k] = rr.compare(t, **v)
  out["pairs"] = pd.DataFrame(pairs).T
  full = x[x.design == "one-out"]
  out["full"] = {k: rr.compare(full, **PAIRS[k]) for k in ("usual", "same")}
  out["level"] = level(x)
  out["lines"] = rr.lines(s).droplevel(0).loc["beyond 14d"]
  out["gamma"] = rr.exponents(s).droplevel(0)
  out["skew"] = rr.skews(x, s)
  by = ("design", "maturity")
  p, e = (rr.daily(x, v, by) for v in (rr.VALUE, rr.USUAL_VALUE))
  p, e = (t.groupby(level=by, observed=True).mean() for t in (p, e))
  out["maturity"] = p.assign(usual=e["strike"])
  return out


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


def levels_between(t, w, x):
  """The volatility at the money at the times x from the total variances w at
  the times t of the kept expiries: five levels that use the two neighbors, and
  six smooth curves through all."""
  i = np.searchsorted(t, x)
  a, b, wa, wb = t[i - 1], t[i], w[i - 1], w[i]
  u, root, log = (
    (f(x) - f(a)) / (f(b) - f(a)) for f in (np.positive, np.sqrt, np.log)
  )
  va, vb = np.sqrt(wa / a), np.sqrt(wb / b)
  v, z, y = np.sqrt(w / t), np.log(t), np.log(x)
  return {
    "$V(0)^2$ linear in $T$ (usual rule)": np.sqrt(((1 - u) * wa + u * wb) / x),
    "$V(0)^2$ a power of $T$ (article)": np.sqrt(wa ** (1 - log) * wb**log / x),
    r"$V(0)$ linear in $\sqrt T$": (
      (1 - root) * np.sqrt(wa) + root * np.sqrt(wb)
    )
    / np.sqrt(x),
    r"volatility linear in $\log T$": (1 - log) * va + log * vb,
    r"volatility linear in $\sqrt T$": (1 - root) * va + root * vb,
  }, [
    np.sqrt(PchipInterpolator(t, w)(x) / x),
    np.sqrt(PchipInterpolator(np.r_[0, t], np.r_[0, w])(x) / x),
    PchipInterpolator(z, v)(y),
    np.sqrt(np.exp(PchipInterpolator(z, np.log(w))(y)) / x),
    CubicSpline(z, v, bc_type="natural")(y),
    Akima1DInterpolator(z, v)(y),
  ]


def atm(root):
  """tab:atm: the mean size of the error of the volatility at the money, in
  percent, at the hidden expiries of SPX beyond two weeks. The kept expiries
  have that of the smiles fitted to all expiries, and the hidden one its own."""
  chains = ("one-out", "monthlies", *SPARSE)
  x, s = load(root, SPX)
  x = x[x.beyond & (x.rule == rr.RULE) & x.design.isin(chains)]
  x = x.drop_duplicates(["snapshot", "design", "e"])
  kept = {}
  for day, g in s.sort_values("T").groupby("snapshot"):
    # the standard monthly contracts settle at the open, 0.6 of a day
    opening = np.isclose(252 * g.tau % 1, 0.6)
    for design, (keep, _) in between(g["T"], opening - 1).items():
      kept[day, design] = g.iloc[keep]
  clocks = {day: g.set_index("T").tau for day, g in s.groupby("snapshot")}
  parts = []
  for at, g in x.groupby(["snapshot", "design"]):
    k = kept[at]
    i = np.searchsorted(k["T"], g["T"])
    ends = k["T"].iloc[i - 1], k["T"].iloc[i]
    if not all(map(np.allclose, ends, (g.T0, g.T1))):
      sys.exit(f"tab:atm: the chain {at} is not that of the run")
    tau = clocks[at[0]].loc[g["T"]].to_numpy()
    two, curves = levels_between(k.tau.to_numpy(), k.atm.to_numpy() ** 2, tau)
    values = two | {f"curve {j}": v for j, v in enumerate(curves)}
    own = np.sqrt(g.own_level.to_numpy() / tau)
    e = {n: 100 * np.log(v / own) for n, v in values.items()}
    parts.append(pd.DataFrame(e, index=g.index).assign(design=at[1]))
  t = pd.concat(parts).groupby("design").agg(lambda v: v.abs().mean())
  run = level(x).xs(True, level="beyond")
  says(
    np.abs(t.iloc[:, :2].to_numpy() - run.loc[t.index]).max(axis=None) < 0.02,
    "tab:atm: the levels are those of the run",
  )
  linear = 50 * np.log(x.level / x.own_level)
  for d in SPARSE:
    v = linear[x.design == d]
    pct(f"LevelHigh{CH[d]}", (v > 0).mean())
    put(f"LevelOff{CH[d]}", v.mean(), 1)
  t = t.loc[[*chains]]
  two, curves = t.iloc[:, :5], t.iloc[:, 5:]
  power = two.iloc[:, 1]
  notes.append(
    f"level, power of time from the best: {(power - two.min(axis=1)).max():.3f}"
  )
  says(
    (power - two.min(axis=1)).max() < 0.02,
    "supplement: the power of time is the best level or within 0.02 of it",
  )
  lines = [row(n, *(cell(v, 2) for v in two[n])) for n in two]
  lines.append(r"\addlinespace")
  for name, v in (
    ("least", curves.min(axis=1)),
    ("greatest", curves.max(axis=1)),
  ):
    lines.append(row(f"six smooth curves, {name}", *(cell(y, 2) for y in v)))
  tables["atm"] = lines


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


def errors(m, rules, fit=MAIN, noise=True, narrow=False):
  """Rows with the errors of the rules, by market and chain."""

  def cells(ds, d):
    t = m[ds][f"days_{fit}"].get(d)
    return None if t is None else error_cells(t, rules, noise)

  return by_market(cells, narrow=narrow)


def errors_across(m, rules):
  """The same with the rules, a dictionary with their names, below each other
  and the chains side by side."""
  for i, ds in enumerate(DATA):
    if i:
      yield r"\addlinespace[2pt]"
    days = m[ds][DAYS]
    chains = [
      error_cells(days[d], (*rules,)) if d in days else ["--"] * len(rules)
      for d in CHAIN
    ]
    for j, name in enumerate(rules.values()):
      yield row("" if j else DATA[ds], name, *(c[j] for c in chains))


def linear(m):
  """tab:linear: averages along rays with the linear variance at the money, and
  the usual rule, with both fits. Then the complete rules: the same two averages
  with the power of time, and the usual rule."""
  rules = (*LINEAR.values(), COMPLETE)

  def cells(ds, d):
    t = [m[ds][f"days_{fit}"][d] for fit in (MAIN, SECOND)]
    for x in t:
      for ours, other in LINEAR.items():
        says(
          x[POWER[ours]].mean() < x[other].mean(),
          f"5.1: closer with the power of time ({ds} {d} {ours})",
        )
    for x in t:
      e = x[[*rules]].mean()
      says(
        (ds == SPX and d in SPARSE)
        or (e[rules[0]] < e[COMPLETE]) == (ds != SPX),
        f"supplement: V along rays with the linear variance ({ds} {d})",
      )
    return [c for x in t for c in error_cells(x, rules)]

  tables["linear"] = by_market(cells, narrow=True)
  tables["complete"] = errors(m, (*POWER.values(), COMPLETE))


def tested(t, rule, ours):
  """The test of Diebold and Mariano between a rule and one of ours at the level
  SIZE, from their errors by day: 1 if the rule is farther from the quotes, -1
  if it is closer, and 0 if the test does not tell them apart."""
  c = rr.diebold_mariano(t[rule], t[ours])
  return int(np.sign(c["t"])) if c["p"] < SIZE else 0


def asterisks(m):
  """5.2 to 5.4 and the appendix on other averages: the rows of the tables in
  which rays are closer than a rule, or farther, by the test of `tested`."""
  found = {
    (ds, d, r): tested(t, r, "rays")
    for ds in DATA
    for d, t in m[ds][DAYS].items()
    for r in TESTED
  }
  for r, name in TESTED.items():
    of = {k[:2]: v for k, v in found.items() if k[2] == r}
    ours, other = ({k for k, v in of.items() if v == s} for s in (1, -1))
    put(f"Test{name}Ours", len(ours))
    put(f"Test{name}Other", len(other))
    neither = {*of} - ours - other
    names = (
      ", ".join(" ".join(k) for k in sorted(rows)) or "none"
      for rows in (other, neither)
    )
    notes.append(
      f"test, {r}: rays closer in {len(ours)} rows, farther in {len(other)}, "
      "no difference in {1} (farther: {0}; no difference: {2})".format(
        next(names), len(neither), next(names)
      )
    )
    if r in (*PUBLISHED[1:], SQUARE):
      says(
        len(ours) == len(of), f"5.3, C: rays are closer than {r} in all rows"
      )
    if r in ("usual", "strike"):
      says(not other, f"5.2: {r} is nowhere closer than rays by the test")
    if r == "strike":
      says(len(ours) == len(of), "5.2: rays are closer than equal strike")
    if r in ("quantiles", "normal"):
      says(
        other == {(SPX, "monthlies")},
        f"5.3, C: {r} is closer by the test in one row only",
      )
    if r == WHITE:
      says(
        ours == {(NDX, "cycle"), (NDX, "monthlies")},
        "5.4: where rays are closer than White's rule",
      )
    if r not in ("usual", "strike", *COST):
      says(
        all(of[ds, d] == 1 for ds in DATA for d in SPARSE),
        f"5.3, C: rays are closer than {r} on every sparse chain",
      )
  monthly = {ds for ds, d, r in found if (d, r) == ("monthlies", "usual")}
  clear = {ds for ds in monthly if found[ds, "monthlies", "usual"]}
  says(
    len(monthly) == len(DATA) and clear == {SPX},
    "1, 5.2: the usual rule on the monthly chains",
  )
  # the paired intervals of the supplement
  apart, paired = [], ("usual", SQUARE, *COST, *PUBLISHED)
  for (ds, d, r), sign in found.items():
    if r in paired:
      t = m[ds][DAYS][d]
      c = rr.versus(t["rays"], t[r])
      side = int(c["change_hi95"] < 0) - int(c["change_lo95"] > 0)
      if side != sign:
        apart.append((ds, d, r))
        says(sign == 0, f"supplement: test without interval ({ds} {d} {r})")
  put("TestPairs", sum(k[2] in paired for k in found))
  put("TestApart", len(apart))
  notes.append(f"interval without zero, but no asterisk: {apart}")


def changes(m, rules, narrow=False):
  """The change of the error from each of the rules to rays, by data set, chain
  and rule, and the rows of a table with their intervals."""
  found = {
    (ds, d, r): rr.versus(t["rays"], t[r])
    for ds in DATA
    for d, t in m[ds][DAYS].items()
    for r in rules
  }

  def cells(ds, d):
    if (ds, d, rules[0]) in found:
      return [interval(found[ds, d, r]) for r in rules]
    return None

  return found, by_market(cells, narrow=narrow)


def dependence(m):
  """5.1: why the intervals draw four weeks together. Over the rows of the
  tables and the rules, the correlation of the differences between a rule and
  rays in one week and the next, and the standard errors from single weeks over
  those from four."""
  near, ratio = [], []
  for q in m.values():
    for t in q[DAYS].values():
      for r in (*FREE[1:], *LOOSE):
        d = (t[r] - t["rays"]).dropna()
        week = d.groupby(rr.blocks(d.index, 1)).mean()
        near.append(week.corr(week.shift().reindex(week.index)))
        ratio.append(rr.standard_error(d, 1) / rr.standard_error(d))
  near, ratio = np.median(near), np.median(ratio)
  notes.append(
    f"weekly differences: correlation {near:.2f} with the week before, "
    f"standard errors from single weeks {ratio:.2f} of those from four"
  )
  says(0.5 < near < 0.7, f"5.1: a correlation of about 0.6 ({near:.2f})")
  says(0.6 < ratio < 0.75, f"supplement: about a third too small ({ratio:.2f})")


def free_cells(m, ds, d):
  """The cells of tab:free for one chain: the errors, and next to those of the
  rule `bass` the share of the days on which it gives no price at some hidden
  expiry."""
  rules, t = ("rays", SQUARE, *PUBLISHED), m[ds][DAYS].get(d)
  if t is None:
    return None
  xs = error_cells(t, rules)
  xs.insert(rules.index("bass") + 1, share(t.bass.isna().mean()))
  return xs


def unpriced(m):
  """5.3 and the supplement: the days on which the rules that solve an equation
  give no price at some hidden expiry, and whether the order of the rules in a
  row of tab:free is another one on the days on which `bass` has one."""
  rules, lost, moved = ["rays", SQUARE, *PUBLISHED], {}, []
  for ds in DATA:
    for d, t in m[ds][DAYS].items():
      lost[ds, d] = t[rules].isna().mean()
      orders = (
        list(x[rules].mean().sort_values().index)
        for x in (t, t[t.bass.notna()])
      )
      if len({*map(tuple, orders)}) > 1:
        moved.append((ds, d))
  lost = pd.DataFrame(lost).T
  says(
    not lost[["rays", SQUARE, "quantiles", "blend"]].any(axis=None),
    "5.3: averages have a price on all days",
  )
  says(not moved, f"5.3: the order of the rules without these days ({moved})")
  span("BassNone", lost.bass)
  rest = lost[["diffusion", "implicit"]].max(axis=None)
  put("RestNone", math.ceil(100 * rest))
  notes.append(f"largest share of days without a price: {lost.max().to_dict()}")


def guaranteed(m):
  """5.3, the appendix on other averages and the supplement: averages of V along
  rays against the other rules that exclude arbitrage."""
  tables["free"] = by_market(partial(free_cells, m), narrow=True)
  unpriced(m)
  tables["variants"] = errors_across(m, {"rays": "$V$", "normal": "normal"})
  change, tables["intervals"] = changes(m, (SQUARE, *PUBLISHED), True)
  change |= changes(m, ("normal",))[0]
  up = {k for k, c in change.items() if c["change_lo95"] > 0}
  down = {k for k, c in change.items() if c["change_hi95"] < 0}
  for (ds, d, r), c in change.items():
    says(
      (ds, d, r) in down or d not in SPARSE,
      f"5.3: on every sparse chain the interval is below zero ({ds} {d} {r})",
    )
    if (ds, d, r) not in down:
      notes.append(f"rays not closer: {ds} {d} {r} {interval(c, 1)}")
  spx = {(SPX, "monthlies")}
  says(
    {k[:2] for k in up if k[2] in PUBLISHED} == spx,
    "supplement: a published rule is closer beyond chance on the monthly chain "
    "of the S&P 500 only",
  )
  says(
    {*change} - up - down
    == {
      (ds, d, r)
      for ds, d in (
        (NDX, "monthlies"),
        (RUT, "cycle"),
        (RUT, "monthlies"),
      )
      for r in ("normal", "quantiles")
    },
    "supplement: the intervals that contain zero",
  )
  says(
    {k[:2] for k in up if k[2] == "normal"} == spx
    and not any(k[2] == SQUARE for k in {*change} - down),
    "supplement: the intervals of V^2 and of normal volatility",
  )
  # in errors relative to those of V along rays
  ratio = {k: 1 / (1 + c["change"]) - 1 for k, c in change.items()}
  square, normal = (
    [v for k, v in ratio.items() if k[2] == r] for r in (SQUARE, "normal")
  )
  put("Rows", len(square))
  says(min(square) > 0, "2.2, 5.3: averages of V^2 are farther in every row")
  span("Variance", square)
  put("NormalCloser", sum(v < 0 for v in normal))
  pct("NormalBest", -min(normal))
  pct("NormalWorst", max(normal))


def squares(m):
  """5.2 to 5.4: averages of V^2 along rays against the other rules."""
  days = {(ds, d): t for ds in DATA for d, t in m[ds][DAYS].items()}

  def gain(k, rule, ours=SQUARE):
    """How much lower the error of V^2 along rays is."""
    e = m[k[0]]["err"].loc[k[1]]
    return 1 - e[ours] / e[rule]

  # against the usual rule, and against V^2 at equal strike with the same level
  cycle, monthly = (
    [k for k in days if k[1] == d] for d in ("cycle", "monthlies")
  )
  span("SquareCycle", [gain(k, "usual") for k in cycle])
  span("SquareMonthly", [gain(k, "usual") for k in monthly])
  sparse = [k for k in days if k[1] in SPARSE]
  span("SquareSparse", [gain(k, "usual") for k in sparse])
  span("SquareStrike", [gain(k, "strike") for k in sparse])
  span(
    "SquareStrikeCycle", [gain((ds, "cycle"), "strike") for ds in (SPX, NDX)]
  )
  same = gain((RUT, "cycle"), "strike")
  says(
    abs(same) < 0.02, f"5.2: about as close on the cycle of RUT ({same:.3f})"
  )
  # how many times the errors of averages of V and of V^2 along rays the errors
  # of the last four published rules are
  for name, ours in (("Cycle", "rays"), ("Square", SQUARE)):
    e = [m[ds]["err"].loc[d] for ds, d in cycle]
    rest = [t[r] / t[ours] for t in e for r in PUBLISHED[1:]]
    put(f"{name}RestLo", min(rest), 1)
    put(f"{name}RestHi", max(rest), 1)
  # the usual rule with rays in place of strikes, and nothing else changed
  linear = [gain(k, "usual", "usual-rays") for k in cycle]
  pct("SquareLinearBest", max(linear))
  pct("SquareLinearWorst", -min(linear))
  found = {
    r: {k: tested(t, r, SQUARE) for k, t in days.items()}
    for r in ("usual", "strike", *COST, *PUBLISHED)
  }
  for r, name in TESTED.items():
    if r in found:
      ours, other = (
        {k for k, v in found[r].items() if v == s} for s in (1, -1)
      )
      put(f"Square{name}Ours", len(ours))
      put(f"Square{name}Other", len(other))
      neither = {*days} - ours - other
      notes.append(
        f"test, V^2 along rays and {r}: closer in {len(ours)} rows, farther in "
        f"{len(other)} {sorted(other)}, no difference: {sorted(neither)}"
      )
  usual = found["usual"]
  says(
    {k for k, v in usual.items() if v < 1} == {*monthly, (RUT, "cycle")}
    and not any(v < 0 for v in usual.values()),
    "5.2: where V^2 along rays is not closer than the usual rule by the test",
  )
  says(
    not any(v < 0 for v in found["strike"].values()),
    "5.2: equal strike is nowhere closer than V^2 along rays by the test",
  )
  says(
    all(v == 1 for r in PUBLISHED[1:] for v in found[r].values()),
    "5.3: V^2 along rays is closer than four published rules in every row",
  )
  says(
    {k for k, v in found["quantiles"].items() if v < 0}
    == {(ds, d) for ds in (SPX, RUT) for d in ("cycle", "monthlies")},
    "5.3: where equal probability is closer than V^2 along rays",
  )
  says(
    all(v < 1 for r in COST for v in found[r].values()),
    "5.4: V^2 along rays is nowhere closer than the rules without a guarantee",
  )
  for r, name in (
    ("rays", ""),
    ("usual", "Usual"),
    ("quantiles", "Prob"),
    ("d1", "One"),
    ("d2", "Two"),
    (WHITE, "White"),
  ):
    c = rr.pooled([*days.values()], SQUARE, r)
    pct(f"PoolSquare{name}", abs(c["change"]))
    notes.append(f"all rows, V^2 along rays from {r}: {interval(c, 1)}")
    says(
      (c["change"] < 0) == (r in ("usual", "quantiles"))
      and c["change_lo95"] * c["change_hi95"] > 0,
      f"5.2 to 5.4: V^2 along rays over all rows, from {r}",
    )


def cost(m):
  """5.4: rays against the rules without a guarantee, by row and over all
  rows."""
  tables["cost"] = errors(m, ("rays", SQUARE, *COST))
  loose = ("rays", *LOOSE)
  tables["loose"] = errors(m, loose, noise=False)
  tables["loose-second"] = errors(m, loose, SECOND, noise=False)
  pairs, tables["changes"] = changes(m, ("usual", *COST))
  pool = {
    (fit, r): rr.pooled(
      [t for ds in DATA for t in m[ds][f"days_{fit}"].values()], "rays", r
    )
    for fit in (MAIN, SECOND)
    for r in (*COST, "shape")
  }
  names = dict(zip(COST, ("One", "Two", "White")))
  for r, name in (names | {"shape": "Shape"}).items():
    # rays are closer than averages at equal delta, and farther than the others
    side = -1 if r in ("d1", "d2") else 1
    for fit, end in ((MAIN, ""), (SECOND, "Second")):
      c = pool[fit, r]
      pct(f"Pool{name}{end}", side * c["change"], digits=1)
      ends = sorted(side * c[f"change_{e}"] for e in ("lo95", "hi95"))
      for x, v in zip(("Lo", "Hi"), ends):
        pct(f"Pool{name}{end}{x}", v, digits=1, sign=True)
      notes.append(f"all rows, {fit}, from {r}: {interval(c, 1)}")
      says(
        (ends[0] > 0) == (r != "d1"),
        "5.4: of the intervals over all rows, only those at equal d1 contain "
        f"zero, with either fit ({fit}, {r})",
      )
  delta = [c["change"] for (*_, r), c in pairs.items() if r in ("d1", "d2")]
  pct("CostDeltaBest", -min(delta))
  pct("CostDeltaWorst", max(delta))
  white = {k[:2]: c for k, c in pairs.items() if k[2] == WHITE}
  pct("CostWhiteMost", max(c["change"] for c in white.values()))
  above = {k for k, c in white.items() if c["change_lo95"] > 0}
  below = {k for k, c in white.items() if c["change_hi95"] < 0}
  notes.append(f"rays closer than White's rule beyond chance: {sorted(below)}")
  notes.append(f"farther beyond chance: {sorted(above)}")
  says(
    below == {(NDX, "cycle"), (NDX, "monthlies")},
    f"5.4: rays are closer than White's rule on two chains of NDX ({below})",
  )
  best = {
    (ds, d): m[ds]["err"].loc[d, "rays"] / m[ds]["err"].loc[d, [*LOOSE]].min()
    for ds, d in white
  }
  says(
    max(best.values()) - 1 <= max(c["change"] for c in white.values()) + 1e-12,
    "1, 5.4: no rule without a guarantee is closer than White's at its best",
  )


def with_svi(root, m):
  """The supplement: the paper's conclusions with raw SVI, and how close both
  fits come to the quotes."""
  days = f"days_{SECOND}"
  tables["usual-second"] = errors(
    m, ("rays", SQUARE, "usual", "strike"), SECOND
  )
  e = {(ds, d): t.mean() for ds in DATA for d, t in m[ds][days].items()}
  few = [k for k in e if k[1] != "monthlies"]
  gains = {
    (k, r): 1 - e[k][r] / e[k]["usual"] for k in e for r in ("rays", SQUARE)
  }
  says(
    min(gains[k, r] for k in few for r in ("rays", SQUARE)) > 0,
    "supplement: SVI, both averages along rays beat the usual rule",
  )
  for name, chains in (("Cycle", ("cycle",)), ("Sparse", SPARSE)):
    for square, r in (("", "rays"), ("Square", SQUARE)):
      v = [gains[k, r] for k in few if k[1] in chains]
      span(f"Svi{square}{name}", v)
  rest = {(k, r): e[k][r] / e[k]["usual"] for k in few for r in PUBLISHED[1:]}
  says(
    min(rest.values()) > 1,
    "supplement: SVI, four rules with a guarantee are behind the usual one",
  )
  put("SviFreeLo", min(rest.values()), 1)
  put("SviFreeHi", max(rest.values()), 1)
  lost, common = {}, {}
  for ds, d in few:
    t = m[ds][days][d]
    lost[ds, d] = t[[*PUBLISHED[1:]]].isna().mean()
    common |= {
      ((ds, d), r): t[r].mean() / t.usual[t[r].notna()].mean()
      for r in PUBLISHED[1:]
    }
  says(
    min(common.values()) > 1,
    "supplement: SVI, the same on the days with a price",
  )
  lost = pd.DataFrame(lost).T.max()
  pct("SviBassNone", lost.bass)
  pct("SviDiffusionNone", lost.diffusion)
  says(not lost[["blend", "implicit"]].any(), "supplement: SVI, days left out")
  for r in COST:
    c = rr.pooled([t for ds in DATA for t in m[ds][days].values()], "rays", r)
    says(c["change"] <= 0.1, f"supplement: SVI, the cost against {r}")
  # the test on every row, and where it has another outcome than with CVI
  test = {
    (fit, k, r): tested(m[k[0]][f"days_{fit}"][k[1]], r, "rays")
    for fit in (MAIN, SECOND)
    for k in e
    for r in ("usual", "strike", SQUARE, *COST, *PUBLISHED)
  }
  turned = [x[1:] for x, v in test.items() if v * test[MAIN, x[1], x[2]] == -1]
  notes.append(f"SVI, a significant difference of the other sign: {turned}")
  says(not turned, "supplement: SVI, no significant difference turns round")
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
  put("SviSmiles", every.smiles[SECOND])
  for fit, end in ((SECOND, ""), (MAIN, "Main")):
    one = s.loc[(fit, SPX)]
    put(f"SviOff{end}", one.off)
    pct(f"SviInside{end}", one.inside, digits=1 if end else 0)
  for ds in (NDX, RUT):
    pct(f"SviInside{KEY[ds]}", s.inside[SECOND, ds])


def comparisons(m):
  """Table 2, and the numbers of 5.1 to 5.4 on the indexes."""
  tables["usual"] = errors(m, ("rays", SQUARE, "usual", "strike"))
  says(
    {
      (ds, d)
      for ds, q in m.items()
      for d in CHAIN
      if d in q["err"].index
      and q["err"].loc[d, "strike"] <= q["err"].loc[d, "rays"]
    }
    == set(),
    "5.2: equal strike is closer than rays on no chain of the table",
  )

  def ratio(ds, d, rule, base="rays"):
    return float(m[ds]["err"].loc[d, rule] / m[ds]["err"].loc[d, base])

  def gain(ds, d, k):
    """How much lower the error along rays is, for a key of PAIRS."""
    return -float(m[ds]["pairs"].loc[(d, k), "change"])

  # every row in which another rule that excludes arbitrage is closer
  for ds, q in m.items():
    for d in CHAIN:
      if d in q["err"].index:
        less = {r: ratio(ds, d, r) - 1 for r in FREE if ratio(ds, d, r) < 1}
        says(
          not less or d not in SPARSE,
          f"5.3: rays have the smallest error on every sparse chain ({ds} {d})",
        )
        if less:
          text = ", ".join(f"{r} {100 * v:+.1f}%" for r, v in less.items())
          notes.append(f"closer than rays: {ds} {d}: {text}")
  sparse = [(ds, d) for ds in DATA for d in SPARSE]
  # 5.3, the published rules on the sparse chains: errors above those along rays
  span("FreeProb", [ratio(*k, "quantiles") - 1 for k in sparse])
  rest = [ratio(*k, r) for k in sparse for r in PUBLISHED[1:]]
  put("FreeRestLo", min(rest), 1)
  put("FreeRestHi", max(rest), 1)
  model_free = [ratio(SPX, d, r) for d in SPARSE for r in PUBLISHED]
  put("MoreLo", min(model_free), 1)
  put("MoreHi", max(model_free), 1)
  month = {ds: ratio(ds, "monthlies", "quantiles") - 1 for ds in DATA}
  pct("MonSpx", -month[SPX])
  pct("MonRest", max(abs(month[ds]) for ds in (NDX, RUT)))
  says(
    month[NDX] * month[RUT] < 0,
    "5.3: equal probability on the monthly chains of the two other indexes, in "
    f"either direction ({month})",
  )

  # the cycle
  cycle = [(ds, "cycle") for ds in DATA]
  span("Cycle", [gain(*k, "usual") for k in cycle])
  span("Monthly", [gain(ds, "monthlies", "usual") for ds, _ in cycle])
  for ds, d in cycle:
    if ds == SPX:
      pct("CycleLinear", -gain(ds, d, "linear"))
  for name, rule in (("Usual", "usual"), ("Rays", "rays")):
    v = [m[ds]["vol"].loc[d, rule] for ds, d in cycle]
    put(f"PointsCycle{name}Lo", 100 * min(v))  # basis points
    put(f"PointsCycle{name}Hi", 100 * max(v))
  span("MidCycle", [gain(*k, "mid") for k in cycle])
  prob = [1 - ratio(RUT, d, "quantiles") for d in ("cycle", "monthlies")]
  span("ProbRut", prob)
  for ds, d in cycle:
    others = {r: ratio(ds, d, r) - 1 for r in PUBLISHED}
    best = min(others.values())
    if ds != RUT:
      pct(f"CycleFree{KEY[ds]}", best)
    says(
      abs(best) < 0.02 if ds == RUT else best > 0.02,
      f"5.3: the closest published rule with a guarantee on the cycle ({ds})",
    )
    notes.append(f"cycle, {ds}: closest with a guarantee: {others}")
    scaled = (WHITE, "d1", "d2", "shape")
    others = {r: 1 - ratio(ds, d, r) for r in scaled}
    says(
      ds != NDX or max(others.values()) < 0.005,
      "supplement: on the cycle of the Nasdaq-100 none is closer",
    )
    if ds != NDX:
      pct(f"CycleCost{KEY[ds]}", max(others.values()))
    notes.append(f"cycle, {ds}: closer without one: {others}")
  # 5.2, against the usual rule and the same level at equal strike
  span("UsualSpx", [gain(SPX, d, "usual") for d in SPARSE])
  span("UsualSparse", [gain(*k, "usual") for k in sparse])
  for d in SPARSE:
    pct(f"Mid{CH[d]}", gain(SPX, d, "mid"))
  full = [m[ds]["err"].loc["one-out"] for ds in DATA]
  put("FullIndex", max(abs(e["usual"] - e["rays"]) for e in full), 3)
  # one of the two errors corrected: the level, or the skew
  v = [1 - ratio(SPX, d, "strike", "usual") for d in SPARSE]
  v += [gain(SPX, d, "linear") for d in SPARSE]
  pct("SpxOneBest", max(v))
  pct("SpxOneWorst", -min(v))
  span("Own", [gain(*k, "own") for k in sparse])
  # supplement, against the accurate rules without a guarantee
  close = {
    (k, r): 1 - ratio(*k, r)
    for k in sparse
    for r in (WHITE, "d1", "d2", "shape")
  }
  n = {r: sum(close[k, r] > 0 for k in sparse) for r in (WHITE, "shape")}
  notes.append(
    f"sparse chains of {len(sparse)} on which a rule is closer than rays: {n}"
  )
  best, worst = max(close, key=close.get), min(close, key=close.get)
  notes.append(f"closest and farthest: {best}, {worst}")
  pct("CloseBest", close[best])
  delta = [v for (_, r), v in close.items() if r in ("d1", "d2")]
  pct("DeltaBest", max(delta))
  pct("DeltaWorst", -min(delta))
  # the supplement on the volatility at the money, with a linear variance
  for d in SPARSE:
    pct(f"Linear{CH[d]}", gain(SPX, d, "linear"), digits=1)
  # Section 4, the level
  r = m[SPX]["level"].loc[("thin-0.8", True)]
  put("LevelLinearFive", r.linear, 1)
  put("LevelPowerFive", r.power, 1)
  at = [m[ds]["level"].loc[(d, True)] for ds, d in sparse]
  says(
    all(r.power < r.linear for r in at),
    "4: the power of time is closer at the money on every sparse chain",
  )


def violations(gaps):
  """5.4: distinct pairs of neighboring expiries with a negative density between
  the quotes of both, over both fits, all chains and both clocks."""
  g = pd.concat(gaps.values())
  key = ["underlying", "day", "T0", "T1"]
  put("Pairs", len(g.drop_duplicates(key)))
  bad = {
    r: len(g[g[f"inner_{r}"] < -1e-9].drop_duplicates(key))
    for r in ("rays", SQUARE, "strike")
  }
  says(
    not (bad["rays"] or bad[SQUARE]),
    "5.4: averages along rays add no arbitrage",
  )
  put("BadUsual", bad["strike"])
  says(
    not (g[g.fit == SECOND].inner_strike < -1e-9).any(),
    "5.4: the usual rule fails with CVI only",
  )
  delta = (g.inner_d1 < -1e-9) | (g.inner_d2 < -1e-9)
  put("BadDelta", len(g[delta].drop_duplicates(key)))
  reach = g.groupby("fit").reach_quoted.max()
  put("ReachFirst", reach[MAIN], 1)
  put("ReachSecond", reach[SECOND], 1)
  says(g.ok_quoted.all(), "2.3: all pairs satisfy the condition")


def fails(g, rule):
  """The pairs of smiles g between which a rule has arbitrage at some date and
  strike between the quotes of both: a negative density, or a total variance
  that falls in time."""
  found = [c for c in (f"inner_{rule}", f"growth_inner_{rule}") if c in g]
  return (g[found] < -1e-9).any(axis=1)


def surface_rows(gaps, fit):
  """The share of the days on which the surface of a rule has arbitrage between
  the quotes, with the main clock: a dictionary, and the rows of a table. A day
  of the chain `cycle` has a surface for each of the three cycles, and all of
  them count, as in fallback.days."""
  chains = {
    "all": "all expiries",
    "cycle": "cycle",
    "thin-0.4": "factor $2.2$",
  }
  found, lines = {}, []
  for ds, label in DATA.items():
    if lines:
      lines.append(r"\addlinespace[2pt]")
    g = gaps[ds]
    g = rr.cycles(g[(g.clock == rr.main_clock(g)) & (g.fit == fit)])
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
  for v, name in ((found, "DaysUsual"), (other, "DaysUsualSecond")):
    pct(name, max(x for (_, _, r), x in v.items() if r == "strike"))
    says(
      all(x == 0 for (_, _, r), x in v.items() if r == "rays"),
      f"5.4: averages of V along rays add no arbitrage ({name})",
    )
  # the pairs of the S&P 500, all expiries kept
  g = gaps[SPX]
  g = g[(g.clock == rr.main_clock(g)) & (g.design == "all")]
  assert not g.duplicated(["snapshot", "fit", "T0", "T1"]).any()
  y = fails(g, WHITE).groupby(g.fit).mean()
  pct("PairShareWhite", y[MAIN])
  pct("PairShareWhiteSecond", y[SECOND])


def with_test(root):
  """Supplement: White's rule where it passes a test between two expiries, and
  averages along rays elsewhere (fallback.py)."""
  t = pd.read_csv(root / "rules-report" / "tested.csv")
  t = t[(t.span == "beyond 14d") & (t.rule == "white-or-rays")]
  same = t[(t.fit == SECOND) & (t.against == WHITE)]
  same = same[same.data.isin(DATA) & same.design.isin(CHAIN)].change
  # "within x%" in the text, so both are rounded up
  put("TestedWhiteSecond", math.ceil(1000 * same.abs().max()) / 10, 1)
  t = t[t.fit == MAIN].set_index(["against", "data", "design"])
  days = pd.read_csv(root / "rules-report" / "tested_days.csv")
  days = days[days.clock == "trading"]
  second = days[days.fit == SECOND].set_index(["data", "design"])
  days = days[days.fit == MAIN].set_index(["data", "design"])
  white, rays = (t.loc[r] for r in (WHITE, rr.RULE))

  def cells(ds, d):
    if (ds, d) not in days.index:
      return None
    r = days.loc[(ds, d)]
    last = share(r.chains_fail), share(r.nights_changed)
    if d == "all":  # it hides nothing
      return ["--"] * 4 + [*last]
    a, b = white.loc[(ds, d)], rays.loc[(ds, d)]
    return [*map(cell, (a.base, a.mix, b.base)), interval(b), *last]

  chains = {"all": "all expiries"} | CHAIN
  tables["tested"] = by_market(cells, chains)
  indexes = [*DATA]
  for x, fit in ((days, ""), (second, "Second")):
    few = x.chains_fail.unstack("design").loc[indexes]
    few = few[[*CHAIN]]
    pct(f"DaysWhiteCycleMost{fit}", few["cycle"].max(), digits=1)
    pct(f"DaysWhiteSparseMost{fit}", few[[*SPARSE]].max().max(), digits=1)
    pct(f"DaysWhiteMonthlyMost{fit}", few["monthlies"].max(), digits=1)
    every = x.chains_fail.unstack("design").loc[indexes, "all"]
    says(
      few.lt(every / 2, axis=0).all(axis=None),
      f"1: White's rule fails on less than half as many days where few "
      f"expiries are kept ({fit})",
    )
    notes.append(
      "days with a failure of White's rule where few expiries are kept over "
      "those between all: "
      + ", ".join(f"{k} {v:.2f}" for k, v in few.max(axis=1).div(every).items())
    )
    nights = x.nights_changed.unstack("design").loc[indexes]
    span(f"NightsAll{fit}", nights["all"])
    span(f"NightsCycle{fit}", nights["cycle"])
  same = white[white.index.isin(DATA, 0) & white.index.isin(CHAIN, 1)].change
  put("TestedWhite", math.ceil(1000 * same.abs().max()) / 10, 1)


def condition(root):
  """The condition for averages of V along rays holds for all pairs of
  neighboring smiles, between all expiries and on the other chains."""
  name = "rules-log/condition.csv"
  t = pd.read_csv(root / name)
  least = t[t.data.isin(DATA)].rays.min()
  says(least == 1, f"2.3: all pairs satisfy the condition (least {least:.5f})")


def falls(root):
  """How far the total variance of White's rule falls between quoted strikes, in
  basis points of volatility (rules_log.py). The largest fall, and whether one
  is larger than half the spread, are over all chains of all indexes."""
  largest = []
  for name, end in (("falls", ""), (FALLS, "Second")):
    t = pd.read_csv(root / f"rules-log/{name}.csv").set_index("design")
    if not end:
      stocks = t[t.data == "stocks"].iloc[0]
    t = t[t.data.isin(DATA)]
    every, few = t.loc[["all"]], t.loc[["cycle", *SPARSE]]
    put(f"FallsMedian{end}", 100 * every["median"].max(), 2)
    put(f"FallsFewMedian{end}", 100 * few["median"].max())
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
    says(
      not (t.above > 0).any(),
      f"5.4: no fall on an index is larger than half the spread ({name})",
    )
    # Pairs with a quote out of line or with a gap in the quotes of an expiry.
    put(f"FallsForced{end}", every.forced.sum())
  put("FallsMost", 100 * max(largest))
  put("FallsStock", 100 * stocks["max"])
  put("FallsStockMedian", 100 * stocks["median"])


def inside(root):
  """5.2: the share of the hidden quotes of the S&P 500 whose price is inside
  the spread, on the cycle."""
  t = pd.read_csv(root / "rules-report" / "levels_inside.csv")
  r = t.set_index(["data", "design", "level"]).loc[(SPX, "cycle")]
  pct("InsideRays", r.loc[rr.LEVEL, rr.RULE])
  pct("InsideUsual", r.loc[rr.USUAL, rr.BASE])


def cycle_choices(root):
  """Supplement: the gain over the usual rule on the cycle with other choices,
  and the share of the hidden quotes whose spread contains the price."""
  t = pd.read_csv(root / "rules-report" / "robust.csv", dtype={"case": str})
  t = t[t.design == "cycle"].set_index(["case", "data"])
  tables["robust-cycle"] = [
    row(label, *(interval(t.loc[(k, ds)]) for ds in DATA))
    for k, label in CASES.items()
  ]
  c = t.loc[["one weight per expiry", "second fit", "no fit"]].reset_index()
  span("CycleOther", -c.change)
  # the rule at equal strike that always excludes arbitrage
  g = pd.read_csv(root / "rules-report" / "main_far.csv")
  g = g[g.data.isin(DATA) & g.design.isin(CHAIN)]
  put("GreaterLo", (g.greater / g.rays).min())
  put("GreaterHi", (g.greater / g.rays).max())


def local(root):
  """5.2: the local volatility of a sparse chain against the full chain's."""
  t = pd.read_csv(root / "rules-report" / "local_rules.csv")
  t = t.set_index(["data", "design"])
  v = t.loc[[(ds, d) for ds in DATA for d in SPARSE]]
  says(
    v.change_hi95.max() < 0,
    "5.2: the local volatility along rays is closer on every sparse chain",
  )
  span("LocalGain", -v.change)
  closer = 1 - v["shape"] / v.rays
  span("LocalShape", closer)
  says(
    closer.min() > 0,
    "5.2: the local volatility of the shape is closer still",
    "LocalShapeLo",
  )
  span("LocalCycle", [-t.loc[(ds, "cycle")].change for ds in DATA])
  for d in ("cycle", *SPARSE):
    for name, c in (("Usual", "usual"), ("Rays", "rays")):
      put(f"LocalPoints{name}{CH[d]}", 100 * t.loc[(SPX, d), c])


def within_two_weeks(root, span_of):
  """5.5: the errors within two weeks on the cycle and the sparse chains of the
  indexes."""
  x = pd.read_csv(root / "rules-report" / "main_maturity.csv")
  x = x.set_index("maturity").loc[span_of].set_index(["data", "design"])
  few = x.loc[(slice(None), ["cycle", *SPARSE]), :]
  span("ShortSame", (few.rays / few.strike - 1).loc[SPX])
  pct("ShortWhite", (1 - few[WHITE] / few.rays).max())
  free = 1 - few.quantiles / few.rays
  pct("ShortFree", free.max())
  says(
    free.min() > 0 and (few[WHITE] < few.rays).all(),
    "5.5: White's rule and equal probability are closer than rays within two "
    "weeks",
  )
  says(
    (few[SQUARE] > few.rays).all(),
    "5.5: averages of V are closer than those of V^2 within two weeks",
  )
  gain = 1 - few.rays / few.usual
  cycle = gain.xs("cycle", level="design")
  span("ShortCycle", cycle)
  gain = gain.drop("cycle", level="design")
  pct("ShortSparse", gain.max())
  none = (SPX, "thin-0.4")
  says(
    abs(gain[none]) < 0.01 < gain.drop(none).min(),
    "5.5: no gain within two weeks on one sparse chain only "
    f"({gain.to_dict()})",
  )


def favored(root, classes):
  """5.2 and the supplement: the exponent of the skew, and the classes of
  maturity in which the rule that it favors, rays below 3/2 and equal strike
  above, is the farther one on a sparse chain."""
  x = pd.read_csv(root / "rules-report" / "exponents.csv")
  x = x.set_index(["data", "maturity"])
  at = ["data", "maturity", "design"]
  e = pd.read_csv(root / "rules-report" / "main_maturity.csv").set_index(at)
  change = (e.rays / e.strike - 1).unstack("design")[[*SPARSE]]
  below = x.g < rr.EVEN
  lost = change.gt(0).where(below, change.lt(0)).loc[x.index]
  lost = lost[lost.any(axis=1)]
  notes.append(
    "the exponent favors the farther rule: "
    + "; ".join(
      f"{' '.join(k)} (exponent {x.g[k]:.2f}, change to rays "
      + ", ".join(f"{100 * v:+.1f}%" for v in change.loc[k])
      + ")"
      for k in lost.index
    )
  )
  one, both = (NDX, classes[0]), (RUT, classes[1])
  says(
    {*lost.index[lost.all(axis=1)]} == {both}
    and {*lost.index} == {one, both, (RUT, classes[0])},
    "5.2 and supplement: the three classes in which the exponent is wrong",
  )
  says(
    all(x.lo95[k] < rr.EVEN < x.hi95[k] for k in (one, both)),
    "supplement: two of the three intervals of the exponent contain 3/2",
  )
  for k, name in (
    (one, "NdxShort"),
    ((RUT, classes[0]), "RutShort"),
    (both, "RutMonth"),
  ):
    put(f"Gamma{name}", x.g[k], 2)
  c = [
    abs(change.loc[k, d])
    for k in lost.index[~lost.all(axis=1)]
    for d in SPARSE
    if lost.loc[k, d]
  ]
  pct("GammaWrong", math.ceil(100 * max(c)) / 100)


def maturities(root, m):
  """Table 3 and the numbers of 5.2."""
  q = m[SPX]
  classes = rr.MATURITY[1]

  def line(label, xs, digits):
    return row(label, *(cell(x, digits) for x in xs.reindex(classes)))

  lines = [line(r"Exponent $\gamma$", q["gamma"].g, 2)]
  for d in SPARSE:
    lines.append(r"\addlinespace")
    lines.append(
      r"\multicolumn{5}{@{}l}{\emph{Kept expiries spaced by a factor "
      + CHAIN[d]
      + r"}}\\"
    )
    s, e = q["skew"].loc[d], q["maturity"].loc[d]
    lines.append(line(r"Skew, equal strike (\%)", s.strike_size, 1))
    lines.append(line(r"Skew, rays (\%)", s.rays_size, 1))
    lines.append(line("Prices, usual rule", e.usual, 3))
    lines.append(line("Prices, equal strike", e.strike, 3))
    lines.append(line("Prices, rays", e.rays, 3))
  tables["maturity"] = lines
  put("GammaShort", q["gamma"].g[classes[0]], 2)
  put("GammaLong", q["gamma"].g[classes[-1]], 1)
  favored(root, classes)
  # the hidden expiries of the sparse chains whose skew the tables leave out
  t = pd.read_csv(root / "rules-report" / "skew.csv")
  t = t[t.design.isin(SPARSE)].groupby("data")[["expiries", "without"]].sum()
  for ds, name in KEY.items():
    put(f"SkewNone{name}", t.without[ds])
    put(f"SkewAll{name}", t.loc[ds].sum())
  line = q["lines"]
  put("LineRaysSpx", line.rays, 1)
  put("LineStrikeSpx", line.strike, 1)
  pct("LineDaysSpx", line.closer)
  within_two_weeks(root, classes[0])
  long = [q["maturity"].loc[(d, c)] for d in SPARSE for c in classes[2:]]
  span("LongSame", [1 - r.rays / r.strike for r in long])
  span("LongUsual", [1 - r.rays / r.usual for r in long])
  # the clock on the full chain: trading against calendar time
  f = [("fit", "=", MAIN), ("design", "=", "one-out"), ("rule", "=", rr.RULE)]
  path = root / f"rules-{SPX}" / "errors.parquet"
  x = pq.read_table(path, columns=COLS, filters=f).to_pandas()
  c = rr.clocks(x[x["T"] * 365 <= rr.SHORT])  # with the linear level
  put("ClockCalendar", c["calendar"], 2)
  put("ClockTrading", c["trading"], 2)


# The rows of the table on the levels.
LEVELS = {
  ("before", "next"): ("Before results", "second hidden"),
  ("before", "ends"): ("", "first and last kept"),
  ("before", "monthly"): ("", "monthly kept"),
  ("ordinary", "next"): ("Ordinary days", "second hidden"),
  ("ordinary", "ends"): ("", "first and last kept"),
  ("ordinary", "monthly"): ("", "monthly kept"),
}


def single_stocks(root):
  """5.5: every rule with the hidden expiry's own volatility at the money, and
  the complete rules."""
  x = pd.read_parquet(root / "stocks" / "errors.parquet")
  g = pd.read_parquet(root / "stocks" / "gaps.parquet")
  for fit, end in ((MAIN, ""), (SECOND, "Second")):
    put(f"ReachStock{end}", g[g.fit == fit].reach_quoted.max(), 1)
  most = ("First", "Second", "Stock", "StockSecond")
  put("ReachMost", max(float(numbers[f"Reach{x}"]) for x in most), 1)
  says(
    g.ok_quoted.all(), "2.3: all pairs of stock smiles satisfy the condition"
  )
  says(
    not (g[f"inner_{rr.RULE}"] < -1e-9).any(),
    "5.4: averages along rays add no arbitrage on the stocks",
  )
  second = {
    name: st.compare(x[(x.fit == SECOND) & (x.window == w) & (x.design == d)])
    for (w, d), name in STOCKS.items()
  }
  for name, c in second.items():
    if name != "BeforeNext":
      pct(f"{name}Second", -c["change"])
    says(
      name == "BeforeNext" or c["change_hi95"] < 0,
      f"5.5: with raw SVI gains except for one design ({name})",
    )
  says(
    second["BeforeNext"]["change"] > 0
    and second["OrdinaryNext"]["change_hi95"] > -0.01,
    "supplement: with raw SVI no gain before announcements and a doubtful one "
    "on ordinary days if the second expiry is hidden",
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
    pct(name, -st.compare(t).get("change", math.nan))
    rest = st.compare(t[t.symbol != "TSLA"])
    pct(f"{name}Rest", -rest.get("change", math.nan))
    if w == "before":
      day = st.daily(t)
      e = {r: day[r].mean() for r in (SQUARE, "normal", "quantiles")}
      e = {r: 1 - v / day["rays"].mean() for r, v in e.items()}
      others.append(e["quantiles"])
      squares.append(e[SQUARE])
      notes.append(
        f"stocks {name}: other rules that exclude arbitrage, from rays: "
        + ", ".join(f"{r} {-100 * v:+.1f}%" for r, v in e.items())
      )
  span("BeforeProb", others)
  span("BeforeSquare", squares)
  says(min(squares) > 0, "5.5: V^2 along rays is closer before announcements")
  # with the linear level and without Tesla
  rest = x[(x.window == "before") & (x.symbol != "TSLA")]
  rest = [
    -st.compare(rest[rest.design == d], value="err")["change"]
    for d in ("next", "ends", "monthly")
  ]
  span("LinearRest", rest)
  # with levels that can be computed
  f = pd.read_csv(root / "stocks" / "levels.csv")
  f = f[f.fit == MAIN].set_index(["window", "design", "level"]).sort_index()
  for level, kind in (("usual", "Complete"), ("linear", "Linear")):
    c = f.loc[("before", "across", level)]
    pct(f"{kind}Across", c.change)  # farther
    pct(f"{kind}AcrossLow", c.change_lo95, sign=True)
    pct(f"{kind}AcrossHigh", c.change_hi95, sign=True)
  says(
    all(f.loc[(*at, "linear"), "change"] < 0 for at in LEVELS),
    "5.5: with the linear variance rays are closer than the usual rule in all "
    "cases of the table",
  )
  lines = []
  for (w, d), start in LEVELS.items():
    if start[0] and lines:
      lines.append(r"\addlinespace[2pt]")
    r = f.loc[(w, d)]
    levels = r.loc[["linear", "power"], ["base", "rays"]]
    changes = (interval(r.loc[v]) for v in ("linear", "usual"))
    lines.append(row(*start, *map(cell, levels.to_numpy().ravel()), *changes))
  tables["stocks-levels"] = lines
  tables["stocks-monthly"] = monthly_stocks(root)
  # the local volatility, against that of the smiles of all expiries
  f = pd.read_csv(root / "stocks" / "local.csv")
  f = f.set_index(["fit", "level", "window"]).sort_index()
  second, f = f.loc[SECOND], f.loc[MAIN]
  tables["stocks-local"] = [
    row(
      name,
      *(
        x
        for window in ("before", "ordinary")
        for r in (f.loc[(level, window)],)
        for x in (cell(r.base, 2), cell(r.rays, 2), interval(r))
      ),
    )
    for level, name in {
      "linear": "linear in time",
      "power": "power of time",
      "own": "the hidden level",
      "usual": "usual rule, and rays with the power of time",
    }.items()
  ]
  pct("LocalStockPower", f.loc[("usual", "before"), "change"])
  pct("LocalStockPowerSecond", second.loc[("usual", "before"), "change"])
  for end, t in (("", f), ("Second", second)):
    t = t.sort_index()
    same = t.drop(index="usual", level="level").change.abs()
    put(f"LocalStockSame{end}", 100 * same.max())
    says(
      same.xs("linear").max() < 0.01,
      "5.5: with the linear variance rays and the usual rule come as close to "
      f"the local volatility of all expiries, within 1% {end}",
    )
    says(
      t.loc[("usual", "before"), "change_lo95"] > 0
      and t.change.xs("ordinary", level="window").abs().max() < 0.012,
      "5.5: the local volatility of the complete rule is farther before "
      f"announcements, and on ordinary days no change is above 1% {end}",
    )
  ordinary = f.xs("ordinary", level="window")
  says(
    (ordinary.change_lo95 < 0).all() and (ordinary.change_hi95 > 0).all(),
    "supplement: with CVI all intervals of ordinary days contain zero",
  )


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
  """5.5: the pairs of smiles of single stocks on which the total variance of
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
  """Section SM7: numbers of the paragraphs on the level and on other rules, and
  the chains and closes that the errors leave out."""
  otm = f"{MAIN}-otm"
  v = pd.read_csv(root / "stocks" / "levels.csv")
  v = v[v.level.eq("power") & v.window.eq("before")]
  v = v[v.design.isin(["next", "ends"])].groupby("fit").change
  span("LevelPower", v.get_group(MAIN))
  span("LevelPowerOtm", v.get_group(otm))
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
    [(MAIN, "before", d, r) for d in (*few, "monthly") for r in three[1:]]
  ]
  says(
    (near.change_lo95 < 0).all() and (near.change_hi95 > 0).all(),
    "supplement: before announcements two other rules are as close as ours",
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
  # chains without a fit, and closes without a price
  f = pd.read_parquet(root / "stocks" / "fits.parquet")
  each = [f[f.fit == fit] for fit in (MAIN, SECOND)]
  lost = [x[~x.ok] for x in each]
  put("StockChains", len(each[0]))
  put("StockChainsNone", len(lost[0]))
  put("StockClosesNone", len(lost[0].drop_duplicates(["symbol", "day"])))
  says(
    len(each[0]) == len(each[1]) and len(lost[0]) == len(lost[1]),
    "supplement: the same number of chains without a fit with either fit",
  )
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
  }
  for r, name in names.items():
    put(f"ClosesNone{name}", lost.get(r, 0))
  says(
    {*lost.index} <= {*names},
    f"supplement: only five rules have closes without a price ({dict(lost)})",
  )


def without_a_price(root):
  """The supplement: the hidden expiries at which the Bass martingale gives no
  price, and the points without a local volatility."""
  few = ["cycle-1", "cycle-2", "cycle-3", "monthlies", *SPARSE]
  lost, total = {}, 0
  for ds in DATA:
    x = pd.read_parquet(
      root / f"rules-{ds}" / "errors.parquet",
      columns=["snapshot", "clock", "design", "e", "T", rr.VALUE],
      filters=[
        ("fit", "==", MAIN),
        ("rule", "==", "bass"),
        ("design", "in", few),
      ],
    )
    x = x[(x.clock == rr.main_clock(x)) & (365 * x["T"] > rr.SHORT)]
    x = x.assign(none=x[rr.VALUE].isna())
    x = x.groupby(["design", "snapshot", "e"], observed=True).none.any()
    lost[ds] = x.sum()
    total += len(x)
    put(f"BassNone{KEY[ds]}", lost[ds])
  put("BassNoneAll", sum(lost.values()))
  put("Hidden", total)
  at = ["snapshot", "fit", "design", "e", "z"]
  none = pd.DataFrame(0, [MAIN, SECOND], ["points", "all", rr.BASE, rr.RULE])
  for ds in DATA:
    v = pd.read_parquet(
      root / f"rules-local-{ds}.parquet",
      columns=[*at, "rule", "full", *{rr.VALUE, rr.USUAL_VALUE}],
      filters=[("rule", "in", [rr.RULE, rr.BASE])],
    )
    one = v.drop_duplicates(at)
    error = v[rr.USUAL_VALUE].where(v.rule == rr.BASE, v[rr.VALUE])
    got = v.full + error
    none["points"] += one.full.notna().groupby(one.fit).sum()
    none["all"] += (one.full.abs() < 1e-9).groupby(one.fit).sum()
    zero = (got.abs() < 1e-9).groupby([v.fit, v.rule]).sum().unstack()
    none[[rr.BASE, rr.RULE]] += zero[[rr.BASE, rr.RULE]]
  notes.append(f"points without a local volatility: {none.to_dict('index')}")
  says(none.points.nunique() == 1, "supplement: as many points with either fit")
  put("LocalPoints", none.points[MAIN])
  for fit, end in ((MAIN, ""), (SECOND, "Second")):
    put(f"LocalNone{end}", none.loc[fit, "all"])
    put(f"LocalNoneFew{end}", none.loc[fit, [rr.BASE, rr.RULE]].max())


def errors_of_the_skew(root):
  """Section 4: the mean size of the relative error of the skew on the chain
  with the factor 5 beyond two weeks, along rays and at equal strike, with three
  volatilities at the money. By Proposition 4.1 the product V(0) V'(0) is linear
  in V(0) along rays and in V(0)^2 at equal strike."""
  run = root / f"rules-{SPX}"
  x = pd.read_parquet(
    run / "errors.parquet",
    columns=["snapshot", "T", "T0", "T1"],
    filters=[
      ("fit", "==", MAIN),
      ("clock", "==", "trading"),
      ("rule", "==", rr.RULE),
      ("design", "==", "thin-0.8"),
    ],
  )
  x = x[365 * x["T"] > rr.SHORT].drop_duplicates(["snapshot", "T"])
  s = pd.read_parquet(run / "smiles.parquet")
  s = s[(s.fit == MAIN) & (s.clock == "trading") & (s.design == "all")]
  s = s.set_index(["snapshot", "T"])[["atm", "slope", "tau"]]
  (a, m, t), (a0, m0, t0), (a1, m1, t1) = (
    s.reindex(pd.MultiIndex.from_frame(x[["snapshot", c]])).to_numpy().T
    for c in ("T", "T0", "T1")
  )
  u = (t - t0) / (t1 - t0)
  power = a0 * (a1 / a0) ** (np.log(t / t0) / np.log(t1 / t0))
  levels = {
    "Own": a,
    "Power": power,
    "Linear": np.sqrt((1 - u) * a0**2 + u * a1**2),
  }
  fine = (a0 < a) & (a < a1) & (m < 0)
  for level, v in levels.items():
    for rule, p in (("Rays", 1), ("Strike", 2)):
      w = (v**p - a0**p) / (a1**p - a0**p)
      e = ((1 - w) * a0 * m0 + w * a1 * m1) / v / m - 1
      put(f"Skew{rule}{level}", 100 * np.abs(e[fine]).mean(), 1)


def products(root):
  """Section 6 and tab:money: rules_money.py on the S&P 500."""
  every = pd.read_csv(root / f"rules-money-{SPX}.csv")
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
  put("Digital", t.loc["digital"]["size"].max(), 1)


def full_chains(m):
  """Supplement: all rules on the full chains, one row for each rule."""
  names = {
    "rays": "$V$ & $k/V$",
    "rays-variance": "$V^2$ & $k/V$",
    "normal": "normal volatility & $(K-F)/B$",
    "quantiles": "strikes & probability",
    "diffusion": r"\multicolumn{2}{@{}l}{local volatility constant in time}",
    "implicit": r"\multicolumn{2}{@{}l}{one implicit step}",
    "bass": r"\multicolumn{2}{@{}l}{Bass martingale}",
    "blend": "call prices & $k$",
    "": "",
    "usual": "$V^2$, linear in time & $k$",
    "strike": "$V^2$ & $k$",
    WHITE: r"$\log V$ & $k/\sqrt T$",
    "d1": "$V$ & $d_1$",
    "d2": "$V$ & $d_2$",
    "shape": "$V^2/V(0)^2$ & $k/V(0)$",
  }
  for r, name in names.items():
    each = (m[ds]["err"].loc["one-out"] for ds in DATA)
    yield row(name, *(cell(e[r]) for e in each)) if r else r"\addlinespace"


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
  m = {ds: market(root, ds) for ds in DATA}
  with ProcessPoolExecutor(4) as pool:
    for ds, days in zip(DATA, pool.map(second_fit, [root] * len(DATA), DATA)):
      m[ds][f"days_{SECOND}"] = days
  gaps = {
    ds: rr.finer(
      pd.read_parquet(root / f"rules-{ds}" / "gaps.parquet"),
      root / f"rules-log-{ds}.parquet",
    )
    for ds in DATA
  }
  tables["samples"] = samples(root)
  atm(root)
  comparisons(m)
  linear(m)
  dependence(m)
  guaranteed(m)
  squares(m)
  cost(m)
  with_svi(root, m)
  asterisks(m)
  violations(gaps)
  surfaces(gaps)
  with_test(root)
  condition(root)
  falls(root)
  errors_of_the_skew(root)
  maturities(root, m)
  inside(root)
  cycle_choices(root)
  local(root)
  single_stocks(root)
  rest_of_stocks(root)
  white_on_stocks(root)
  without_a_price(root)
  products(root)
  tables["rules-full"] = full_chains(m)
  assert {*tables} == {*OWN}
  text = {name: "\n".join(lines) + "\n" for name, lines in tables.items()}
  for name in copied:
    rows = (root / "tables" / f"{name}.tex").read_text()
    # A rule that the paper does not have, and other names in some labels.
    skip = r"$\log V$ & $k/V$"
    rows = "\n".join(x for x in rows.split("\n") if skip not in x)
    for old, new in (
      (r"$\log V^2$", r"$\log V$"),
      ("Bass construction", "Bass martingale"),
      ("Smiles of the second fit", "Smiles of raw SVI"),
      ("nothing hidden", "all expiries"),
      (r"$V_0$, $\lambda V_1$", r"$V_a$, $\lambda V_b$"),
      (r"greater of $V_a$, $\lambda V_b$", r"$\max(V_a,\lambda V_b)$"),
      (r"$k/\sqrt t$", r"$k/\sqrt T$"),
    ):
      rows = rows.replace(old, new)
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
