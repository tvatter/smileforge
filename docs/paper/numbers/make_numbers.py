"""Every number of Sections 4 to 6 of the article, and the rows of its tables.

  make paper-numbers RESULTS=DIR
  python -B docs/paper/numbers/make_numbers.py RESULTS [--out DIR]

It needs the evaluation code, experiments.benchmark, on the path. RESULTS is the
folder of one complete run: every data set in rules-DATASET/, the tables of
`bench rules-report` in rules-report/, the products in rules-money-DATASET.csv,
the single stocks with their report in stocks/, the tables of `rules_log report`
in rules-log/, those of smiles.py in smiles-DATASET.csv, and in tables/ the rows
that these reports write with --tex (rules_tex.py). The program names what is
missing and stops. The errors, the means over days and the bootstrap by blocks
of weeks are those of rules_report.py.

It reads the article and the supplement and writes what they use: numbers.tex,
with one macro for each number, and tables/NAME.tex for each \\rows{NAME}. The
rows are its own (OWN) or a copy from RESULTS/tables, and other files in tables/
are removed. The first line of every file has a hash of the results and the
commit of the evaluation code (`header`); checks/headers.py compares these
lines. A macro that the text uses and that is not defined here is an error, and
those that it does not use are listed.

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
DATA = {  # name in the tables, days that served to choose the level
  "spx-2023-24": (r"SPX, 2023--2024$^\dagger$", "June 2023--Dec.\\ 2024"),
  "spx-2026": ("SPX, 2026", "Jan.--Dec.\\ 2026"),
  "ndx": ("Nasdaq-100", "June 2023--Dec.\\ 2026"),
  "rut": ("Russell 2000", "June 2023--Dec.\\ 2026"),
  "btc-2022-24": ("Bitcoin", "2022--2024"),
  "eth-2022-24": ("Ether", "2022--2024"),
}
KEY = dict(zip(DATA, ("Old", "Spx", "Ndx", "Rut", "Btc", "Eth")))
SPX, INDEXES, COINS = (
  ("spx-2023-24", "spx-2026"),
  ("ndx", "rut"),
  ("btc-2022-24", "eth-2022-24"),
)
# The other data sets. Of these only the pairs of neighboring smiles are read.
LATE = ("spx-dev", "spx-test")
OTHERS = (*LATE, "btc-test", "eth-test", "crypto-dev")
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
# The chains of each data set in tab:surfaces of the supplement.
SURFACES = {
  "spx-2023-24": ("all", "cycle", "thin-0.4"),
  "spx-dev": ("all", "cycle", "thin-0.4"),
  "spx-test": ("all", "cycle", "thin-0.4"),
  "spx-2026": ("all", "cycle", "thin-0.4"),
  "ndx": ("all", "cycle", "thin-0.4"),
  "rut": ("all", "cycle", "thin-0.4"),
  "btc-2022-24": ("all", "thin-0.4"),
  "eth-2022-24": ("all", "thin-0.4"),
}
# The data sets of Table 1, in its order.
SAMPLES = (
  "spx-2023-24",
  "spx-dev",
  "spx-test",
  "spx-2026",
  *INDEXES,
  *COINS,
)
# The quotes on which the volatility at the money was chosen, and their name in
# the macros.
CHOICE = {"spx-2023-24": "Old", "spx-dev": "Dev"}
CLOSE = ["symbol", "announcement", "day", "design"]
WHITE = "white"
# The averages of V^2 along rays, next to those of V in Tables 2, 4 and 5, and
# the other rules that exclude arbitrage.
SQUARE = "rays-variance"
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
LABELS = {ds: label for ds, (label, _) in DATA.items()} | {
  "spx-test": r"SPX, July--Dec.\ 2025",
  "spx-dev": r"SPX, Jan.--June 2025$^\dagger$",
}
# The choices of rules_report.robust that the table on the cycle shows.
CASES = {
  "as scored": "As in the other tables, blocks of 4 weeks",
  "one weight per expiry": "One weight for each hidden expiry",
  "single weeks": "Single weeks",
  "blocks of 13 weeks": "Blocks of 13 weeks",
  "second fit": "Smiles of raw SVI",
  "no fit": "Smiles without a fit",
  "since July 2025": "From July 2025 on",
  **{year: year for year in ("2023", "2024", "2025", "2026")},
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
  *rr.LEVELS.values(),
  "mid_err",
  "mid_power",
  "vol_err",
  "vol_power",
  "level",
  "power_level",
  "own_level",
]
# Averages along rays against another rule: with the levels of the article, with
# the same level, with the hidden expiry's own, with the linear one, and with
# the levels of the article by the distance to the mid.
PAIRS = {
  "usual": dict(value="power", against="err"),
  "same": dict(value="power"),
  "own": dict(value="own"),
  "linear": dict(value="err"),
  "mid": dict(value="mid_power", against="mid_err"),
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
  "level-choice",
  "usual",
  "free",
  "variants",
  "cost",
  "changes",
  "usual-second",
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
REPORTS = {
  "rules-report/sample.csv": DATA,
  "rules-report/exponents.csv": ("spx-2023-24", *LATE),
  "rules-report/local_rules.csv": DATA,
  "rules-report/tested.csv": (*DATA, *LATE),
  "rules-report/robust.csv": (*SPX, *INDEXES),
  "rules-report/maturity.csv": (*DATA, *LATE),
  "rules-report/power_maturity.csv": (*DATA, *LATE),
  "rules-report/power_far.csv": DATA,
  "rules-report/tested_days.csv": (*DATA, *LATE),
  "rules-log/condition.csv": (*DATA, *LATE, "btc-test", "eth-test"),
}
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
      for ds in {**DATA, **CHOICE}
      for t in ("errors", "smiles")
    ),
    *(
      f"rules-{ds}/{t}.parquet"
      for ds in (*DATA, *OTHERS)
      for t in ("gaps", "fits")
    ),
    *(f"smiles-{ds}.csv" for ds in (*DATA, *OTHERS)),
    *REPORTS,
    *(f"rules-money-{ds}.csv" for ds in SPX),
    *(f"stocks/{t}.parquet" for t in ("errors", "gaps", "chains")),
    *(f"rules-log-{ds}.parquet" for ds in (*DATA, *OTHERS, "stocks")),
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
    chains = SPARSE if ds in COINS else CHAIN
    check(f"rules-{ds}/errors.parquet", COLS, ("one-out", *chains), RULES)
  parts = [f"inner_{r}" for r in (*CHECKED, SQUARE)]
  parts += [f"growth_inner_{WHITE}", "ok_quoted", "reach_quoted"]
  for ds in (*DATA, *OTHERS):
    chains = CHAIN if ds in (*SPX, *LATE, *INDEXES) else SPARSE
    check(f"rules-{ds}/gaps.parquet", parts, ("all", *chains))
  for name, sets in REPORTS.items():
    if short := {*sets} - {*pd.read_csv(root / name).data}:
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
  volatility. `usual` and `usual-rays` average V^2 with the linear level, at
  equal strike and along rays."""
  out = []
  for unit in ("", "vol_"):
    parts = {}
    for design, g in x[x.beyond].groupby("design", observed=True):
      p, e = rr.daily(g, unit + "power"), rr.daily(g, unit + "err")
      parts[design] = p.mean().rename({}).to_dict() | {
        "usual": e["strike"].mean(),
        "usual-rays": e[SQUARE].mean(),
      }
    out.append(pd.DataFrame(parts).T)
  return out


def by_day(x):
  """The errors of the rules on each day, beyond two weeks: a table for each
  chain of tab:loose, with `usual` as a column."""
  out = {}
  for design, g in x[x.beyond].groupby("design", observed=True):
    if design in CHAIN:
      usual = rr.daily(g, "err")["strike"]
      out[design] = rr.daily(g, "power").assign(usual=usual)
  return out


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


def near(x):
  """The share of the hidden expiries beyond two weeks that are within a day of
  a kept one, by design, and on the sparse chains the change from the usual rule
  with them and without."""
  x = x[x.beyond]
  gap = np.minimum(x["T"] - x["T0"], x["T1"] - x["T"])
  x = x.assign(close=365 * gap < 1.01)
  one = x.drop_duplicates(["snapshot", "part", "e"])
  changes = {
    d: [
      rr.compare(y[y.design == d], **PAIRS["usual"])["change"]
      for y in (x, x[~x.close])
    ]
    for d in SPARSE
  }
  return one.groupby("design").close.mean(), changes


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
  if ds in SPX:
    out["near"] = near(x)
  if ds not in COINS:
    out["gamma"] = rr.exponents(s).droplevel(0)
    out["skew"] = rr.skews(x, s)
    by = ("design", "maturity")
    p, e = (rr.daily(x, v, by) for v in ("power", "err"))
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


def by_market(cells, chains=CHAIN, sets=DATA, narrow=False):
  """Rows: market and chain, those that a market has. `cells` gives the other
  cells of a row. If `narrow`, the market has a line of its own above its
  chains, which saves a column."""
  for i, ds in enumerate(sets):
    label = LABELS[ds]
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
  """Table 1: the days of each market, and the closes of the single stocks, on
  calls and in the first two designs."""
  t = pd.read_csv(root / "rules-report" / "sample.csv").set_index("data")
  dagger = r"$^\dagger$"
  for ds in SAMPLES:
    label, period = DATA.get(ds) or (LABELS[ds], None)
    mark = dagger if dagger in label else ""
    label, _, rest = label.replace(dagger, "").partition(",")
    days, expiries = t.loc[ds, ["days", "expiries"]]
    period = period or rest.strip()
    yield row(label + mark, period, f"{days:,.0f}", f"{expiries:.0f}")
  only = [("fit", "==", MAIN), ("design", "in", ["next", "ends"])]
  t = pd.read_parquet(
    root / "stocks" / "errors.parquet", columns=CLOSE, filters=only
  )
  t = t.drop_duplicates(CLOSE[:3])
  c = pd.read_parquet(root / "stocks" / "chains.parquet")
  c = c[(c.options == "calls") & c.use].groupby(CLOSE[:3]).size()
  c = c.reindex(pd.MultiIndex.from_frame(t[CLOSE[:3]]))
  days = f"{len(t):,}"
  yield row("19 stocks", "June 2023--Dec.\\ 2025", days, f"{c.mean():.0f}")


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


def level_choice(root):
  """tab:level-choice: the mean size of the error of the volatility at the
  money, in percent, at the hidden expiries of SPX beyond two weeks, on the
  quotes on which the level was chosen. The kept expiries have that of the
  smiles fitted to all expiries, and the hidden one its own."""
  chains = ("one-out", "monthlies", *SPARSE)
  found = {}
  for ds, name in CHOICE.items():
    x, s = load(root, ds)
    x = x[x.beyond & (x.rule == rr.RULE) & x.design.isin(chains)]
    x = x.drop_duplicates(["snapshot", "design", "e"])
    kept = {}
    for day, g in s.sort_values("T").groupby("snapshot"):
      # the standard monthly contracts settle at the open, 0.6 of a day
      opening = np.isclose(252 * g.tau % 1, 0.6)
      for design, (keep, _) in between(g["T"], opening - 1).items():
        kept[day, design] = g.iloc[keep]
    parts = []
    for at, g in x.groupby(["snapshot", "design"]):
      k = kept[at]
      i = np.searchsorted(k["T"], g["T"])
      if not (
        np.allclose(k["T"].iloc[i - 1], g.T0)
        and np.allclose(k["T"].iloc[i], g.T1)
      ):
        sys.exit(f"tab:level-choice: the chain {at} is not that of the run")
      clock = s[s.snapshot == at[0]].set_index("T").tau
      tau = clock.loc[g["T"]].to_numpy()
      two, curves = levels_between(k.tau.to_numpy(), k.atm.to_numpy() ** 2, tau)
      values = two | {f"curve {j}": v for j, v in enumerate(curves)}
      own = np.sqrt(g.own_level.to_numpy() / tau)
      e = {n: 100 * np.log(v / own) for n, v in values.items()}
      parts.append(pd.DataFrame(e, index=g.index).assign(design=at[1]))
    e = pd.concat(parts).groupby("design")
    size = e.agg(lambda v: v.abs().mean())
    found[ds] = size
    run = level(x).xs(True, level="beyond")
    says(
      np.abs(size.iloc[:, :2].to_numpy() - run.loc[size.index]).max(axis=None)
      < 0.02,
      f"tab:level-choice: the levels are those of the run ({ds})",
    )
    linear = 50 * np.log(x.level / x.own_level)
    for d in SPARSE:
      v = linear[x.design == d]
      pct(f"LevelHigh{name}{CH[d]}", (v > 0).mean())
      put(f"LevelOff{name}{CH[d]}", v.mean(), 1)
  t = pd.concat(found, names=["data"])
  at = [(ds, d) for d in chains for ds in CHOICE]
  t = t.loc[at]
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
  tables["level-choice"] = lines


def error_cells(t, rules, noise=True):
  """The errors of the rules on one chain, the smallest in bold. With `noise`
  they have the standard error of each in parentheses, and an asterisk at each
  rule that differs from the first one (`tested`)."""
  r = t[[*rules]].mean()
  xs = [cell(v, bold=f"{v:.3f}" == f"{r.min():.3f}") for v in r]
  if noise:
    each = [f"{rr.standard_error(t[k]):.2f}" for k in rules]
    star = [""] + ["$^*$" if tested(t, k, "rays") else GAP for k in rules[1:]]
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
      yield row("" if j else LABELS[ds], name, *(c[j] for c in chains))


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
    if r in ("quantiles", "normal"):
      says(
        other == {("spx-2023-24", "monthlies")},
        f"5.3, C: {r} is closer by the test in one row only",
      )
    if r == WHITE:
      says(
        ours == {("ndx", "cycle"), ("ndx", "monthlies")}
        and not any(ds in COINS for ds, _ in other),
        "5.4: where rays are closer than White's rule, and the coins",
      )
    if r not in ("usual", "strike", *COST):
      says(
        all(of[ds, d] == 1 for ds in DATA for d in SPARSE),
        f"5.3, C: rays are closer than {r} on every sparse chain",
      )
  monthly = {ds for ds, d, r in found if (d, r) == ("monthlies", "usual")}
  clear = {ds for ds in monthly if found[ds, "monthlies", "usual"]}
  says(
    len(monthly) == 4 and clear == {"spx-2026"},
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
  says(0.4 < near < 0.6, f"5.1: a correlation of about 0.5 ({near:.2f})")
  says(0.6 < ratio < 0.75, f"5.1: about a third too small ({ratio:.2f})")
  weeks = m["spx-2026"][DAYS]["cycle"].index
  put("BlocksSpx", len({*rr.blocks(weeks, rr.WEEKS)}))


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
  spx = {(ds, "monthlies") for ds in SPX}
  says(
    {k[:2] for k in up if k[2] in PUBLISHED} == spx,
    "5.3: a published rule is closer beyond chance on the monthly chains of "
    "SPX only",
  )
  says(
    {*change} - up - down
    == {
      (ds, d, r)
      for ds, d in (
        ("spx-2023-24", "cycle"),
        ("ndx", "monthlies"),
        ("rut", "cycle"),
        ("rut", "monthlies"),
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
  old = ("spx-2023-24", "monthlies")
  span("SquareMonthly", [gain(k, "usual") for k in monthly if k != old])
  pct("SquareMonthlyOld", -gain(old, "usual"))
  for name, coins in (("Index", False), ("Coin", True)):
    sparse = [k for k in days if k[1] in SPARSE and (k[0] in COINS) == coins]
    span(f"Square{name}", [gain(k, "usual") for k in sparse])
  sparse = [k for k in days if k[1] in SPARSE]
  span("SquareStrike", [gain(k, "strike") for k in sparse])
  pct("SquareStrikeOld", -gain(old, "strike"))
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
    {k for k, v in usual.items() if v < 1} == {*monthly, ("rut", "cycle")}
    and not any(v < 0 for v in usual.values()),
    "5.2: where V^2 along rays is not closer than the usual rule by the test",
  )
  says(
    {k for k, v in found["strike"].items() if v < 0} == {old},
    "5.2: equal strike is closer than V^2 along rays by the test in one row",
  )
  says(
    all(v == 1 for r in PUBLISHED[1:] for v in found[r].values()),
    "5.3: V^2 along rays is closer than four published rules in every row",
  )
  says(
    {k for k, v in found["quantiles"].items() if v < 0}
    == {(ds, d) for ds in (*SPX, "rut") for d in ("cycle", "monthlies")}
    - {("spx-2026", "cycle")},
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
        ends[0] > 0,
        f"5.4: the interval over all rows excludes zero ({fit}, {r})",
      )
  for name, drop in (("Index", COINS), ("Out", ("spx-2023-24",))):
    part = [t for ds in DATA if ds not in drop for t in m[ds][DAYS].values()]
    c = rr.pooled(part, "rays", WHITE)
    notes.append(
      f"all rows but {', '.join(drop)}, from white: {interval(c, 1)}"
    )
    pct(f"PoolWhite{name}", c["change"], digits=1)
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
    below == {("ndx", "cycle"), ("ndx", "monthlies")},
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
  few = [k for k in e if k[0] not in COINS and k[1] != "monthlies"]
  gains = {
    (k, r): 1 - e[k][r] / e[k]["usual"] for k in e for r in ("rays", SQUARE)
  }
  says(len(few) == 12, "supplement: twelve cases with few expiries")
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
    pd.read_csv(root / f"smiles-{ds}.csv") for ds in (*DATA, *OTHERS)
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
  svi, cvi = s.loc[SECOND].loc[[*DATA]], s.loc[MAIN].loc["spx-2026"]
  put("SviSmiles", every.smiles[SECOND])
  put("SviOff", svi.off["spx-2026"])
  put("SviOffMain", cvi.off)
  pct("SviInside", svi.inside["spx-2026"])
  late = [s.inside[SECOND, ds] for ds in LATE]
  rest = svi.inside.drop("spx-2026")
  span("SviInsideLate", late)
  span("SviInsideRest", rest)
  says(
    max(late) < svi.inside["spx-2026"] < rest.min(),
    "supplement: SVI is farther from the quotes on SPX in 2025 than in 2026, "
    "and closer on the other samples",
  )
  pct("SviInsideMain", cvi.inside, digits=1)


def comparisons(m):
  """Table 2, and the numbers of 5.1 to 5.4 on the six markets."""
  tables["usual"] = errors(m, ("rays", SQUARE, "usual", "strike"))
  says(
    {
      (ds, d)
      for ds, q in m.items()
      for d in CHAIN
      if d in q["err"].index
      and q["err"].loc[d, "strike"] <= q["err"].loc[d, "rays"]
    }
    == {("spx-2023-24", "monthlies")},
    "5.2: equal strike is closer than rays on one chain of the table only",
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
  model_free = [
    ratio(ds, d, r)
    for ds in SPX
    for d in SPARSE
    for r in ("quantiles", "implicit", "bass", "blend")
  ]
  put("MoreLo", min(model_free), 1)
  put("MoreHi", max(model_free), 1)
  span("MonSpx", [1 - ratio(ds, "monthlies", "quantiles") for ds in SPX])
  pct("MonRut", 1 - ratio("rut", "monthlies", "quantiles"))
  pct("MonNdx", ratio("ndx", "monthlies", "quantiles") - 1)
  two = [abs(ratio(ds, "monthlies", "quantiles") - 1) for ds in INDEXES]
  says(max(two) == two[0], "5.3: of the two indexes the Nasdaq-100 has more")

  # the cycle, which only the indexes have
  cycle = [(ds, "cycle") for ds in (*SPX, *INDEXES)]
  span("Cycle", [gain(*k, "usual") for k in cycle])
  span("Monthly", [gain(ds, "monthlies", "usual") for ds, _ in cycle])
  for ds, d in cycle:
    if ds in SPX:
      pct(f"CycleLinear{KEY[ds]}", -gain(ds, d, "linear"))
  for name, rule in (("Usual", "usual"), ("Rays", "rays")):
    v = [m[ds]["vol"].loc[d, rule] for ds, d in cycle]
    put(f"PointsCycle{name}Lo", 100 * min(v))  # basis points
    put(f"PointsCycle{name}Hi", 100 * max(v))
  span("MidCycle", [gain(*k, "mid") for k in cycle])
  for ds, d in cycle:
    others = {r: ratio(ds, d, r) - 1 for r in PUBLISHED}
    best = min(others.values())
    if ds != "rut":
      pct(f"CycleFree{KEY[ds]}", abs(best))
    says(
      (best < 0) == (ds == "spx-2023-24")
      or (ds == "rut" and abs(best) < 0.015),
      f"5.3: the closest published rule with a guarantee on the cycle ({ds})",
    )
    notes.append(f"cycle, {ds}: closest with a guarantee: {others}")
    scaled = (WHITE, "d1", "d2", "shape")
    others = {r: 1 - ratio(ds, d, r) for r in scaled}
    says(
      ds != "ndx" or max(others.values()) < 0.005,
      "supplement: on the cycle of the Nasdaq-100 none is closer",
    )
    if ds != "ndx":
      pct(f"CycleCost{KEY[ds]}", max(others.values()))
    notes.append(f"cycle, {ds}: closer without one: {others}")
  # 5.2, against the usual rule and the same level at equal strike
  for name, sets in (("Spx", SPX), ("Coin", COINS)):
    span("Usual" + name, [gain(ds, d, "usual") for ds in sets for d in SPARSE])
  four = [gain(ds, d, "usual") for ds in (*SPX, *INDEXES) for d in SPARSE]
  span("UsualIndexAll", four)
  v = m["spx-2026"]["vol"].loc["thin-0.8"]
  put("PointsUsualFive", 100 * v.usual)
  put("PointsRaysFive", 100 * v.rays)
  for d in SPARSE:
    pct(f"Mid{CH[d]}", gain("spx-2026", d, "mid"))
  full = [m[ds]["err"].loc["one-out"] for ds in (*SPX, *INDEXES)]
  put("FullIndex", max(abs(e["usual"] - e["rays"]) for e in full), 3)
  every = [(ds, d) for ds in COINS for d in ("one-out", *SPARSE)]
  span("CoinRays", [gain(*k, "same") for k in every])
  v = [1 - ratio(ds, d, "strike", "usual") for ds in SPX for d in SPARSE]
  pct("SpxLevelBest", max(v))
  pct("SpxLevelWorst", -min(v))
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
  coin = [v for (k, _), v in close.items() if k[0] in COINS]
  put("CloseCoin", np.ceil(100 * max(abs(v) for v in coin)))
  notes.append(f"the same on the coins: {-max(coin):+.3f} to {-min(coin):+.3f}")
  delta = [v for (_, r), v in close.items() if r in ("d1", "d2")]
  pct("DeltaBest", max(delta))
  pct("DeltaWorst", -min(delta))
  # the supplement on the volatility at the money, with a linear variance
  pct("FirstTwo", -gain("spx-2023-24", "thin-0.4", "linear"))
  pct("FirstFive", -gain("spx-2023-24", "thin-0.8", "linear"))
  # Section 4, the level
  r = m["spx-2026"]["level"].loc[("thin-0.8", True)]
  put("LevelLinearFive", r.linear, 1)
  put("LevelPowerFive", r.power, 1)
  at = [m[ds]["level"].loc[(d, True)] for ds, d in sparse]
  says(
    all(r.power < r.linear for r in at),
    "4: the power of time is closer at the money on every sparse chain",
  )


def expiries_near(m):
  """5.1: hidden expiries of SPX beyond two weeks and within a day of a kept
  one, and the change from the usual rule without them."""
  share = pd.concat([m[ds]["near"][0] for ds in SPX], axis=1).mean(axis=1)
  notes.append(
    "hidden expiries within a day of a kept one: "
    + ", ".join(f"{d} {v:.3f}" for d, v in share.items())
  )
  for ds in SPX:
    for d, (a, b) in m[ds]["near"][1].items():
      notes.append(
        f"without expiries within a day of a kept one: {ds} {d} "
        f"{a:+.3f} -> {b:+.3f}"
      )
      says(
        abs(a - b) < 0.02,
        f"5.1: the gain is the same without these expiries ({ds} {d})",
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
  put("ReachMost", reach.max(), 1)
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
  for ds, designs in SURFACES.items():
    if lines:
      lines.append(r"\addlinespace[2pt]")
    g, label = gaps[ds], LABELS[ds]
    g = rr.cycles(g[(g.clock == rr.main_clock(g)) & (g.fit == fit)])
    for design in designs:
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
    {ds: v[ds, "all", WHITE] for ds in SURFACES} for v in (found, other)
  )
  for name, v in (("White", first), ("Second", second)):
    index = [v[ds] for ds in SURFACES if ds not in COINS]
    span(f"Days{name}", index)
    span(f"Days{name}Coin", [v[ds] for ds in COINS])
    notes.append(
      f"days with a failure of White's rule between all expiries, {name}: "
      + ", ".join(f"{k} {x:.3f}" for k, x in v.items())
    )
    span(f"Days{name}Spx", [v[ds] for ds in (*SPX, *LATE)])
  says(
    all(first[ds] < second[ds] for ds in (*SPX, *LATE))
    and all(first[ds] > second[ds] for ds in INDEXES),
    "supplement: with raw SVI White's rule fails on more days of SPX "
    "and on fewer of the two other indexes",
  )
  says(
    all(abs(found[ds, "all", "shape"] - first[ds]) < 0.06 for ds in SURFACES),
    "supplement: the shape fails on about as many days as White's rule",
  )
  for v, name in ((found, "DaysUsual"), (other, "DaysUsualSecond")):
    pct(name, max(x for (_, _, r), x in v.items() if r == "strike"))
    says(
      all(x == 0 for (_, _, r), x in v.items() if r == "rays"),
      f"5.4: averages of V along rays add no arbitrage ({name})",
    )
  # the pairs of SPX in 2026, all expiries kept
  g = gaps["spx-2026"]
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
  sets = ("spx-2023-24", *LATE, "spx-2026", *INDEXES, *COINS)
  tables["tested"] = by_market(cells, chains, sets)
  indexes = [*SPX, *LATE, *INDEXES]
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
  least = t[t.data.isin(REPORTS[name])].rays.min()
  says(least == 1, f"2.3: all pairs satisfy the condition (least {least:.5f})")


def falls(root):
  """How far the total variance of White's rule falls between quoted strikes, in
  basis points of volatility (rules_log.py). The largest fall, and whether one
  is larger than half the spread, are over all chains of all indexes."""
  largest = []
  for name, end, most in (("falls", "", 4), (FALLS, "Second", 4)):
    t = pd.read_csv(root / f"rules-log/{name}.csv").set_index("design")
    if not end:
      stocks = t[t.data == "stocks"].iloc[0]
    t = t[t.data.isin([*SPX, *LATE, *INDEXES])]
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
    says(
      every.forced.sum() == most,
      f"supplement: the quotes force {every.forced.sum()} falls, not {most} "
      f"({name})",
    )
  put("FallsMost", 100 * max(largest))
  put("FallsStock", 100 * stocks["max"])
  put("FallsStockMedian", 100 * stocks["median"])
  says(stocks.forced == 0, f"supplement: {stocks.forced} forced on the stocks")


def cycle_choices(root):
  """Supplement: the gain over the usual rule on the cycle with other choices,
  and the share of the hidden quotes whose spread contains the price."""
  t = pd.read_csv(root / "rules-report" / "robust.csv", dtype={"case": str})
  t = t[t.design == "cycle"].set_index(["case", "data"])
  sets = (*SPX, *INDEXES)
  tables["robust-cycle"] = [
    row(
      label,
      *(
        interval(t.loc[(k, ds)]) if (k, ds) in t.index else "--" for ds in sets
      ),
    )
    for k, label in CASES.items()
  ]
  c = t.loc[["one weight per expiry", "second fit", "no fit"]].reset_index()
  span("CycleOther", -c[c.data.isin(sets)].change)
  # single years, in which the text has the rays as the farther ones
  every = pd.read_csv(root / "rules-report" / "robust.csv", dtype={"case": str})
  every = every.set_index(["case", "data", "design"]).sort_index()
  year = {
    "RutYearCycle": ("rut", "cycle"),
    "RutYearMonthly": ("rut", "monthlies"),
    "NdxYearMonthly": ("ndx", "monthlies"),
    "SpxYearMonthly": ("spx-2023-24", "monthlies"),
  }
  for name, at in year.items():
    x = every.loc[("2023", *at)]
    pct(name, x.change)
    says(
      x.change_lo95 < 0 < x.change_hi95,
      f"5.2: the intervals of 2023 contain zero ({at})",
    )
  x = every.loc[("2024", "rut", "cycle")]
  says(
    x.change_lo95 < 0 < x.change_hi95 or abs(x.change) < 0.06,
    "5.2: no clear gain on the cycle of the Russell 2000 in 2024",
  )
  x = every.reset_index()
  x = x[x.case.str.fullmatch(r"20\d\d") & x.data.isin(DATA)]
  x = x[x.design.isin(SPARSE)].set_index(["data", "case"]).change
  says(x.max() < 0, "5.2: rays are closer in every year on the sparse chains")
  worst = x.drop(("rut", "2024")).max()
  says(worst < -0.03, f"5.2: the least gain of the other years ({worst:.3f})")
  span("RutYearSparse", -x.loc[("rut", "2024")])
  # the rule at equal strike that always excludes arbitrage
  g = pd.read_csv(root / "rules-report" / "power_far.csv")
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
  span("LocalCycle", [-t.loc[(ds, "cycle")].change for ds in (*SPX, *INDEXES)])
  for d in ("cycle", *SPARSE):
    for name, c in (("Usual", "usual"), ("Rays", "rays")):
      put(f"LocalPoints{name}{CH[d]}", 100 * t.loc[("spx-2026", d), c])


def within_two_weeks(root, span_of):
  """5.5: the errors within two weeks on the cycle and the sparse chains of all
  samples of the indexes, with the level a power of time, and those of the usual
  rule."""
  x, usual = (
    pd.read_csv(root / "rules-report" / f"{name}.csv")
    .set_index("maturity")
    .loc[span_of]
    .set_index(["data", "design"])
    for name in ("power_maturity", "maturity")
  )
  x["usual"] = usual.strike
  spx = [*SPX, *LATE]
  x = x.loc[[*spx, *INDEXES]]
  few = x.loc[(slice(None), ["cycle", *SPARSE]), :]
  span("ShortSame", (few.rays / few.strike - 1).loc[spx])
  says(
    (few.rays > few.strike).loc[spx].all(),
    "5.5: equal strike is closer than rays on SPX within two weeks",
  )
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
  pct("ShortSparseBest", gain.max())
  pct("ShortSparseWorst", -gain.min())


def maturities(root, m):
  """Table 3 and the numbers of 5.2."""
  q = m["spx-2026"]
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
  e = pd.read_csv(root / "rules-report" / "exponents.csv")
  e = e[e.maturity == classes[0]].set_index("data").g
  e = e[["spx-dev", "spx-2023-24", "spx-test"]]
  put("GammaShortLo", e.min(), 2)
  put("GammaShortHi", e.max(), 2)
  # the hidden expiries of the sparse chains whose skew the tables leave out
  t = pd.read_csv(root / "rules-report" / "skew.csv")
  t = t[t.design.isin(SPARSE)].groupby("data")[["expiries", "without"]].sum()
  for ds, name in {
    "spx-2023-24": "Old",
    "spx-dev": "Dev",
    "ndx": "Ndx",
    "rut": "Rut",
  }.items():
    put(f"SkewNone{name}", t.without[ds])
    put(f"SkewAll{name}", t.loc[ds].sum())
  says(
    not t.without[["spx-2026", "spx-test"]].any(),
    "tab:maturity of the article, and SPX from July to December 2025 in the "
    "supplement: no expiry without a skew",
  )
  spx, btc, eth = (m[ds]["lines"] for ds in ("spx-2026", *COINS))
  put("LineRaysSpx", spx.rays, 1)
  put("LineStrikeSpx", spx.strike, 1)
  pct("LineDaysSpx", spx.closer)
  put("LineRaysBtc", btc.rays)
  put("LineStrikeBtc", btc.strike)
  put("LineStrikeEth", eth.strike)
  within_two_weeks(root, classes[0])
  long = [q["maturity"].loc[(d, c)] for d in SPARSE for c in classes[2:]]
  span("LongSame", [1 - r.rays / r.strike for r in long])
  span("LongUsual", [1 - r.rays / r.usual for r in long])
  # the clock on the full chain: trading against calendar time
  f = [("fit", "=", MAIN), ("design", "=", "one-out"), ("rule", "=", rr.RULE)]
  path = root / "rules-spx-2026" / "errors.parquet"
  x = pq.read_table(path, columns=COLS, filters=f).to_pandas()
  c = rr.clocks(x[x["T"] * 365 <= rr.SHORT])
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
  says(
    g.reach_quoted.max() <= float(numbers["ReachMost"]),
    "1: the condition on the stocks",
  )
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
      c["change_lo95"] < 0 and (c["change_hi95"] < 0) == name.endswith("Ends"),
      f"5.5: with raw SVI gains if all between are hidden ({name})",
    )
  says(
    0 < second["BeforeNext"]["change"] < 0.02,
    "supplement: with raw SVI no gain before announcements",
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
  g = log[log.fit == SECOND].sort_values("growth").drop_duplicates(at)
  bad = g.growth < -1e-9
  pct("WhiteStockSecond", bad.mean())
  later = bad.groupby(g.window).mean()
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
  g = log[log.fit == MAIN].sort_values("growth").drop_duplicates(at)
  put("WhiteStockHalf", (g.growth.lt(-1e-9) & g.half.notna()).sum())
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


def products(root):
  """Section 6 and tab:money: rules_money.py on the S&P 500."""
  old, new = (
    pd.read_csv(root / f"rules-money-{ds}.csv").set_index(
      ["design", "product", "z"]
    )
    for ds in SPX
  )
  t = new.loc["thin-0.4"]
  # in basis points of volatility
  put("HalfSpread", 100 * t.loc[("forward", 0), "half"])
  put("SwapHalf", 100 * t.loc[("variance", 0), "half"])
  put("Swap", 100 * t.loc[("variance", 0), "size"])
  # the hidden expiries at which one of the rules has no price for the call
  # that starts there, as its surface has no local volatility somewhere
  none = {
    d: [t.none[d, "forward", 0] / t.n[d, "forward", 0] for t in (old, new)]
    for d in ("one-out", "thin-0.4")
  }
  span("ForwardNoneFull", none["one-out"])
  span("ForwardNoneTwo", none["thin-0.4"])
  says(
    not any(
      t.none[d, x, z]
      for t in (old, new)
      for d, x, z in t.index
      if x in ("digital", "variance")
    ),
    "supplement: every rule has a price for the products that pay at one date",
  )
  every = pd.concat([old, new], keys=SPX, names=["data"])
  for x in ("forward", "local"):
    v = every.xs(x, level="product")["size"].unstack("design")
    v = v["one-out"] / v["thin-0.4"]
    notes.append(
      f"products, {x}: the change on the full chain over that at 2.2: "
      + ", ".join(f"{ds} {z} {r:.2f}" for (ds, z), r in v.items())
    )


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
    for ds in (*DATA, *OTHERS)
  }
  tables["samples"] = samples(root)
  level_choice(root)
  comparisons(m)
  dependence(m)
  guaranteed(m)
  squares(m)
  cost(m)
  with_svi(root, m)
  asterisks(m)
  expiries_near(m)
  violations(gaps)
  surfaces(gaps)
  with_test(root)
  condition(root)
  falls(root)
  maturities(root, m)
  cycle_choices(root)
  local(root)
  single_stocks(root)
  white_on_stocks(root)
  products(root)
  tables["rules-full"] = full_chains(m)
  assert {*tables} == {*OWN}
  text = {name: "\n".join(lines) + "\n" for name, lines in tables.items()}
  for name in copied:
    rows = (root / "tables" / f"{name}.tex").read_text()
    rows = "\n".join(
      x for x in rows.split("\n") if r"$\log V$ & $k/V$" not in x
    )
    # The results come from earlier code, with other names in some labels and
    # a row for averages of log V along rays, which the paper does not have.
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
    sys.exit(f"used in the text, but not defined here: {', '.join(lost)}")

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
