"""Every number of Sections 4 to 6 of the article, and the rows of its tables.

  make paper-numbers RESULTS=DIR
  python -B docs/paper/numbers/make_numbers.py RESULTS [--out DIR]

It needs the evaluation code, experiments.benchmark, on the path. RESULTS is the
folder of one complete run: every data set in rules-DATASET/, the tables of
`bench rules-report` in rules-report/, the products in rules-money-spx-2026.csv,
the single stocks with their report in stocks/, the tables of `rules_log report`
in rules-log/, and in tables/ the rows that these reports write with --tex
(rules_tex.py). The program names what is missing and stops. The errors, the
means over days and the bootstrap by weeks are those of rules_report.py.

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
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
  from experiments.benchmark import rules_report as rr
  from experiments.benchmark import rules_sets as rs
  from experiments.benchmark import stocks as st
except ImportError as error:
  sys.exit(
    f"no evaluation code ({error}): put the folder src with "
    "experiments/benchmark/rules_report.py on PYTHONPATH"
  )

PAPER = Path(__file__).resolve().parents[1]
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
# The use of each data set in Table 1, in its order.
USES = {
  "spx-2023-24": "claims, choice",
  "spx-dev": "choice",
  "spx-test": "neither",
  "spx-2026": "claims",
  "ndx": "claims",
  "rut": "claims",
  "btc-2022-24": "claims",
  "eth-2022-24": "claims",
}
CLOSE = ["symbol", "announcement", "day", "design"]
WHITE = "white"
FREE = (
  "rays",
  "rays-variance",
  "normal",
  "quantiles",
  "diffusion",
  "implicit",
  "bass",
  "blend",
)
LOOSE = ("usual", "strike", WHITE, "d1", "d2", "shape", "rays-log")
COST = ("d1", "d2", WHITE)  # in the article, the others in the supplement
RULES = {*FREE, *LOOSE} - {"usual"}  # `usual` is `strike` with another level
LABELS = {ds: label for ds, (label, _) in DATA.items()} | {
  "spx-test": r"SPX, July--Dec.\ 2025",
  "spx-dev": r"SPX, Jan.--June 2025$^\dagger$",
}
# The choices of rules_report.robust that the table on the cycle shows.
CASES = {
  "as scored": "As in the other tables",
  "one weight per expiry": "One weight for each hidden expiry",
  "blocks of 4 weeks": "Blocks of 4 weeks",
  "blocks of 13 weeks": "Blocks of 13 weeks",
  "CVI": "Smiles fitted by CVI",
  "no fit": "Smiles without a fit",
  "since July 2025": "From July 2025 on",
  **{year: year for year in ("2023", "2024", "2025", "2026")},
}
# The rules whose averages can have arbitrage, in the order of tab:surfaces.
CHECKED = ("rays", "strike", WHITE, "d1", "d2", "shape", "rays-log")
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
  "usual",
  "free",
  "cost",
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
    *(f"rules-{ds}/{t}.parquet" for ds in DATA for t in ("errors", "smiles")),
    *(f"rules-{ds}/gaps.parquet" for ds in (*DATA, *OTHERS)),
    *REPORTS,
    "rules-money-spx-2026.csv",
    *(f"stocks/{t}.parquet" for t in ("errors", "gaps", "chains")),
    "rules-log-stocks.parquet",
    *(f"stocks/{t}.csv" for t in ("levels", "local", "rules")),
    *(f"rules-log/{t}.csv" for t in ("falls", "falls_cvi", *STOCK_FALLS)),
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
  parts = [f"{part}_{r}" for r in CHECKED for part in ("g", "inner")]
  parts += [f"growth_{WHITE}"]  # the reports leave out the test without it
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


def load(root, ds, fit="lscw"):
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
  """Mean errors beyond two weeks by design and rule, `usual` included, and
  the same for points of volatility."""
  out = []
  for unit in ("", "vol_"):
    parts = {}
    for design, g in x[x.beyond].groupby("design", observed=True):
      p, e = rr.daily(g, unit + "power"), rr.daily(g, unit + "err")
      parts[design] = p.mean().rename({}).to_dict() | {
        "usual": e["strike"].mean()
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
  return by_day(load(root, ds, "cvi")[0])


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
  out["days_lscw"] = by_day(x)
  pairs, free = {}, {}
  for design, t in x[x.beyond].groupby("design", observed=True):
    for k, v in PAIRS.items():
      pairs[design, k] = rr.compare(t, **v)
    for r in ("rays-variance", "normal", "quantiles"):
      free[design, r] = rr.compare(t, base=r, value="power")
  out["pairs"], out["free"] = pd.DataFrame(pairs).T, free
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


def by_market(cells, chains=CHAIN, sets=DATA):
  """Rows: market and chain, those that a market has. `cells` gives the other
  cells of a row."""
  for i, ds in enumerate(sets):
    label = LABELS[ds]
    if i:
      yield r"\addlinespace[2pt]"
    for d, chain in chains.items():
      if xs := cells(ds, d):
        yield row(label, chain, *xs)
        label = ""


def samples(root):
  """Table 1: the days of each market, and the closes of the single stocks on
  which the claims were tested."""
  t = pd.read_csv(root / "rules-report" / "sample.csv").set_index("data")
  for ds, use in USES.items():
    label, period = DATA.get(ds) or (LABELS[ds], None)
    label, _, rest = label.replace(r"$^\dagger$", "").partition(",")
    days, expiries = t.loc[ds, ["days", "expiries"]]
    period = period or rest.strip()
    yield row(label, period, f"{days:,.0f}", f"{expiries:.0f}", use)
  t = pd.read_parquet(root / "stocks" / "errors.parquet", columns=CLOSE)
  t = t[t.design.isin(["next", "ends"])].drop_duplicates(CLOSE[:3])
  c = pd.read_parquet(root / "stocks" / "chains.parquet")
  c = c[(c.options == "calls") & c.use].groupby(CLOSE[:3]).size()
  c = c.reindex(pd.MultiIndex.from_frame(t[CLOSE[:3]]))
  days = f"{len(t):,}"
  period = "June 2023--Dec.\\ 2025"
  yield row("19 stocks", period, days, f"{c.mean():.0f}", "claims")


def errors(m, rules, last=None, sets=None, fit="lscw"):
  """Rows with the errors of the rules, the smallest in bold. With `last`, a
  last cell with the change from the usual rule. With `sets`, the rules of the
  confidence set of a row have a star."""

  def cells(ds, d):
    if d not in m[ds][f"days_{fit}"]:
      return None
    r = m[ds][f"days_{fit}"][d][list(rules)].mean()
    xs = [cell(v, bold=f"{v:.3f}" == f"{r.min():.3f}") for v in r]
    if sets:
      star = r"\rlap{$^*$}"
      xs = [x + star * (k in sets[ds, d]) for k, x in zip(r.index, xs)]
    return xs + ([interval(m[ds]["pairs"].loc[(d, "usual")])] if last else [])

  return by_market(cells)


def confidence_sets(m):
  """The tables of 5.3 and of the supplement with the confidence sets, and how
  often averages along rays are in them."""
  rows = [(ds, d) for ds in DATA for d in CHAIN if d in m[ds]["days_lscw"]]
  loose = ("rays", *LOOSE)

  def sets(rules, fit="lscw", block=1):
    return {
      (ds, d): rs.members(m[ds][f"days_{fit}"][d][list(rules)], block)
      for ds, d in rows
    }

  def note(name, found):
    out = [f"{ds} {d}" for (ds, d), s in found.items() if "rays" not in s]
    alone = [f"{ds} {d}" for (ds, d), s in found.items() if s == ["rays"]]
    notes.append(
      f"confidence sets, {name}: without rays in {len(out)} of {len(found)} "
      f"rows ({', '.join(out)}), with rays alone in {len(alone)} "
      f"({', '.join(alone)})"
    )
    return len(out), len(alone)

  free = sets(FREE)
  tables["free"] = errors(m, FREE, sets=free)
  out, alone = note("rules with a guarantee, first fit", free)
  put("FreeAlone", alone)
  put("FreeOut", out)
  says(
    all(s == ["rays"] for (_, d), s in free.items() if d in SPARSE),
    "5.3: rays are the only member of the set on every sparse chain",
  )
  says(
    {k for k, s in free.items() if "rays" not in s}
    == {(ds, "monthlies") for ds in (*SPX, "rut")},
    "5.3: rays are outside the set on the monthly chains of SPX and the "
    "Russell 2000 only",
  )
  says(
    all(free[ds, "cycle"] == ["rays"] for ds in ("spx-2026", "ndx"))
    and all(
      free[ds, "cycle"] == ["rays", "normal", "quantiles"]
      for ds in ("spx-2023-24", "rut")
    ),
    "5.3: the sets on the cycle",
  )
  second = sets(FREE, "cvi")
  note("rules with a guarantee, second fit", second)
  says(
    {k for k in rows if ("rays" in free[k]) != ("rays" in second[k])}
    == {("spx-2023-24", "cycle")},
    "supplement: with the second fit rays leave the set of the rules with a "
    "guarantee on the cycle of 2023 and 2024, and no other row changes",
  )
  four = sets(FREE, block=4)
  note("rules with a guarantee, first fit, 4 weeks", four)
  says(
    {k for k in rows if ("rays" in free[k]) != ("rays" in four[k])}
    == {("rut", "monthlies")},
    "supplement: with blocks of 4 weeks rays come into the set of the rules "
    "with a guarantee on the monthly chain of the Russell 2000, and no other "
    "row changes",
  )

  first = sets(loose)
  tables["loose"] = errors(m, loose, sets=first)
  second = sets(loose, "cvi")
  tables["loose-second"] = errors(m, loose, sets=second, fit="cvi")
  put("SetRows", len(rows))
  put("SetOut", note("all rules without a guarantee, first fit", first)[0])
  put("SetOutSecond", note("the same, second fit", second)[0])
  four = sets(loose, block=4)
  put("SetOutFour", note("the same, first fit, 4 weeks", four)[0])
  four = sets(loose, "cvi", 4)
  put("SetOutSecondFour", note("the same, second fit, 4 weeks", four)[0])
  for found in (first, second):
    says(
      {k for k in rows if WHITE not in found[k] and "rays" in found[k]}
      == {("ndx", "cycle"), ("ndx", "monthlies")},
      "supplement: White's rule is outside the set and rays are inside on the "
      "cycle and the monthly chain of the Nasdaq-100 only",
    )


def cost(m):
  """5.4: the change of the error from the rules without a guarantee to averages
  along rays, by row and over all rows."""
  pairs = {
    (ds, d, r): rr.versus(t["rays"], t[r])
    for ds in DATA
    for d, t in m[ds]["days_lscw"].items()
    for r in COST
  }
  pool = {
    (fit, r): rs.pooled(
      [t for ds in DATA for t in m[ds][f"days_{fit}"].values()], "rays", r
    )
    for fit in ("lscw", "cvi")
    for r in (*COST, "shape", "rays-log")
  }

  def cells(ds, d):
    if (ds, d, WHITE) in pairs:
      return [interval(pairs[ds, d, r], 1) for r in COST]
    return None

  tables["cost"] = [
    *by_market(cells),
    r"\midrule",
    row("All rows", "", *(interval(pool["lscw", r], 1) for r in COST)),
  ]
  names = dict(zip(COST, ("One", "Two", "White")))
  for r, name in (names | {"shape": "Shape", "rays-log": "Log"}).items():
    # rays are closer than averages at equal delta, and farther than the others
    side = -1 if r in ("d1", "d2") else 1
    for fit, end in (("lscw", ""), ("cvi", "Second")):
      c = pool[fit, r]
      pct(f"Pool{name}{end}", side * c["change"], digits=1)
      notes.append(f"all rows, {fit}, from {r}: {interval(c, 1)}")
      says(
        min(side * c["change_lo95"], side * c["change_hi95"]) > 0,
        f"5.4: the interval over all rows excludes zero ({fit}, {r})",
      )
  for name, drop in (("Index", COINS), ("Out", ("spx-2023-24",))):
    part = [
      t for ds in DATA if ds not in drop for t in m[ds]["days_lscw"].values()
    ]
    pct(f"PoolWhite{name}", rs.pooled(part, "rays", WHITE)["change"], digits=1)
  delta = [c["change"] for (*_, r), c in pairs.items() if r != WHITE]
  pct("CostDeltaBest", -min(delta))
  pct("CostDeltaWorst", max(delta))
  white = {k[:2]: c for k, c in pairs.items() if k[2] == WHITE}
  pct("CostWhiteMost", max(c["change"] for c in white.values()))
  put("CostWhiteAbove", sum(c["change_lo95"] > 0 for c in white.values()))
  below = [k for k, c in white.items() if c["change_hi95"] < 0]
  says(
    {*below} == {("ndx", "cycle"), ("ndx", "monthlies")},
    f"5.4: rays are closer than White's rule on two chains of NDX ({below})",
  )
  says(
    all(
      c["change_lo95"] <= 0 <= c["change_hi95"]
      for (ds, _), c in white.items()
      if ds in COINS
    ),
    "5.4: on bitcoin and ether all intervals from White's rule contain zero",
  )
  worst = {
    k: m[k[0]]["days_lscw"][k[1]].mean()[list(LOOSE)].min() for k in white
  }
  worst = {
    k: m[k[0]]["err"].loc[k[1], "rays"] / v - 1 for k, v in worst.items()
  }
  says(
    max(worst.values()) <= max(c["change"] for c in white.values()) + 1e-12,
    "1, 5.4: no rule without a guarantee is closer than White's at its best",
  )


def comparisons(m):
  """Table 2, and the numbers of 5.1 to 5.4 on the six markets."""
  tables["usual"] = errors(m, ("rays", "usual", "strike"), last=True)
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
  rows = [(ds, d) for ds in DATA for d in CHAIN if d in m[ds]["err"].index]
  says(
    all(ratio(*k, "rays-variance") > 1 for k in rows),
    "2.3: averages of V^2 along rays are farther than those of V",
  )
  # 5.3, on the sparse chains: errors above those along rays
  both = ("normal", "quantiles")
  span("FreeVar", [ratio(*k, "rays-variance") - 1 for k in sparse])
  span("FreeNormal", [ratio(*k, r) - 1 for k in sparse for r in both])
  models = ("diffusion", "implicit", "bass", "blend")
  rest = [ratio(*k, r) for k in sparse for r in models]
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
  span("MonSpx", [1 - ratio(ds, "monthlies", r) for ds in SPX for r in both])
  span("MonRut", [1 - ratio("rut", "monthlies", r) for r in both])
  pct("MonNdxLo", min(ratio("ndx", "monthlies", r) - 1 for r in both))

  # the cycle, which only the indexes have
  cycle = [(ds, "cycle") for ds in (*SPX, *INDEXES)]
  span("Cycle", [gain(*k, "usual") for k in cycle])
  span("Monthly", [gain(ds, "monthlies", "usual") for ds, _ in cycle])
  for ds, d in cycle:
    if ds in SPX:
      pct(f"CycleLinear{KEY[ds]}", -gain(ds, d, "linear"))
  for name, rule in (("Usual", "usual"), ("Rays", "rays")):
    v = [m[ds]["vol"].loc[d, rule] for ds, d in cycle]
    put(f"PointsCycle{name}Lo", min(v), 2)
    put(f"PointsCycle{name}Hi", max(v), 2)
  span("MidCycle", [gain(*k, "mid") for k in cycle])
  for ds, d in cycle:
    others = {r: ratio(ds, d, r) - 1 for r in FREE[1:]}
    best = min(others.values())
    if ds != "rut":
      pct(f"CycleFree{KEY[ds]}", abs(best))
    if ds == "spx-2023-24":
      pct("CycleProbOld", -others["quantiles"])
    says(
      (best < 0) == (ds == "spx-2023-24")
      or (ds == "rut" and abs(best) < 0.015),
      f"5.3: the closest rule with a guarantee on the cycle ({ds})",
    )
    notes.append(f"cycle, {ds}: closest with a guarantee: {others}")
    scaled = (WHITE, "d1", "d2", "shape", "rays-log")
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
  put("PointsUsualFive", v.usual, 2)
  put("PointsRaysFive", v.rays, 2)
  for d in SPARSE:
    pct(f"Mid{CH[d]}", gain("spx-2026", d, "mid"))
  for ds in COINS:
    pct(f"CoinFull{KEY[ds]}", -m[ds]["full"]["same"]["change"])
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
    for r in (WHITE, "d1", "d2", "shape", "rays-log")
  }
  n = {
    r: sum(close[k, r] > 0 for k in sparse)
    for r in (WHITE, "shape", "rays-log")
  }
  notes.append(
    f"sparse chains of {len(sparse)} on which a rule is closer than rays: {n}"
  )
  logs = {k: 1 - ratio(*k, "rays-log") for k in rows}
  pct("LogBest", max(logs.values()))
  notes.append(
    f"averages of log V along rays are closer than those of V in "
    f"{sum(v > 0 for v in logs.values())} of {len(logs)} rows of tab:loose"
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
  # from White's rule to log V along rays, and from there to V
  for name, a, b in (
    ("StepCoord", "rays-log", WHITE),
    ("StepLog", "rays", "rays-log"),
  ):
    step = {k: ratio(*k, a, b) - 1 for k in rows}
    span(name, step.values(), sign=True)
  # 5.1, the claims that failed
  pct("FirstTwo", -gain("spx-2023-24", "thin-0.4", "linear"))
  pct("FirstFive", -gain("spx-2023-24", "thin-0.8", "linear"))
  put("RutFull", m["rut"]["full"]["usual"]["diff"], 4)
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
  """5.4: distinct pairs of neighboring expiries with a negative density, over
  both fits, all chains and both clocks."""
  g = pd.concat(gaps.values())
  key = ["underlying", "day", "T0", "T1"]
  put("Pairs", len(g.drop_duplicates(key)))
  bad = {
    r: len(g[g[f"g_{r}"] < -1e-9].drop_duplicates(key))
    for r in ("rays", "strike", "rays-log")
  }
  says(not bad["rays"], "5.4: averages along rays never fail")
  put("BadUsual", bad["strike"])
  put("BadLog", bad["rays-log"])
  reach = g.groupby("fit").reach.max()
  put("ReachFirst", reach["lscw"], 1)
  put("ReachSecond", reach["cvi"], 1)


def fails(g, rule, parts=("g", "growth")):
  """The pairs of smiles g between which a rule has arbitrage at some date and
  strike: a negative density, or a total variance that falls in time. With the
  parts INSIDE, at strikes between the quotes of both smiles."""
  found = [c for c in (f"{part}_{rule}" for part in parts) if c in g]
  return (g[found] < -1e-9).any(axis=1)


INSIDE = ("inner", "growth_inner")


def surface_rows(gaps, fit):
  """The share of the days on which the surface of a rule has arbitrage, at any
  strike and between quoted strikes, with the main clock: a dictionary, and the
  rows of a table. A day of the chain `cycle` has a surface for each of the
  three cycles, and all of them count, as in fallback.days."""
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
        v = found[ds, design, r] = [
          bad.groupby([y.snapshot, y.part]).any().mean()
          for bad in (fails(y, r), fails(y, r, INSIDE))
        ]
        cells.append(f"{share(v[0])} ({share(v[1])})" if v[0] else "0")
      lines.append(row(label, chains[design], *cells))
      label = ""
      notes.append(f"surfaces {fit} {ds} {design}: {y.snapshot.nunique()} days")
  return found, lines


def surfaces(gaps):
  """tab:surfaces of the supplement, with either fit."""
  found, tables["surfaces"] = surface_rows(gaps, "lscw")
  other, tables["surfaces-second"] = surface_rows(gaps, "cvi")
  second = {ds: other[ds, "all", WHITE] for ds in SURFACES}
  # White's rule between all expiries
  every, quoted = (
    pd.Series({ds: found[ds, "all", WHITE][i] for ds in SURFACES})
    for i in (0, 1)
  )
  span("DaysWhiteSpx", every[["spx-2026", *LATE]])
  span("DaysWhiteSpxQuoted", quoted[["spx-2026", *LATE]])
  pct("DaysWhiteOldAll", every["spx-2023-24"])
  index = every[[*SPX, *LATE, *INDEXES]]
  pct("DaysWhiteIndexLo", index.min())
  says(index.max() == every.max(), "5.4: SPX in 2026 has the most days")
  says(
    every.idxmax() == "spx-2026",
    "5.4: SPX in 2026 is the worst sample for White's rule",
  )
  # the same with the second fit
  notes.append(
    "days with a failure of White's rule between all expiries, second fit: "
    + ", ".join(f"{k} {a:.3f} ({b:.3f})" for k, (a, b) in second.items())
  )
  index, coin = (
    [second[ds] for ds in SURFACES if (ds in COINS) == c] for c in (False, True)
  )
  span("DaysSecond", [v[0] for v in index])
  span("DaysSecondQuoted", [v[1] for v in index])
  span("DaysSecondCoin", [v[0] for v in coin])
  most = max(v[0] for (_, _, r), v in other.items() if r == "strike")
  pct("DaysUsualSecond", most)
  says(
    all(v[0] == 0 for (_, _, r), v in other.items() if r == "rays"),
    "SM5: no failure of rays with the second fit",
  )
  for r, name, most in (
    ("rays", "rays", 0),
    ("strike", "the usual rule", 0.015),
  ):
    bad = [k[:2] for k, v in found.items() if k[2] == r and v[0] > most]
    says(not bad, f"supplement: {name} hardly ever fails (but {bad})")
  logs = {k[:2]: v for k, v in found.items() if k[2] == "rays-log" and v[0]}
  notes.append(f"share of the days with arbitrage, log V: {logs}")
  says(
    all(v[0] < 0.005 and v[1] == 0 for v in logs.values()),
    "supplement: averages of log V fail on nearly no day, beyond the quotes",
  )
  # the pairs of SPX in 2026, all expiries kept
  g = gaps["spx-2026"]
  g = g[(g.clock == rr.main_clock(g)) & (g.design == "all")]
  assert not g.duplicated(["snapshot", "fit", "T0", "T1"]).any()
  y = fails(g, WHITE).groupby(g.fit).mean()
  pct("PairShareWhite", y["lscw"])
  pct("PairShareWhiteSecond", y["cvi"])


def with_test(root):
  """Supplement: White's rule where it passes a test between two expiries, and
  averages along rays elsewhere (fallback.py)."""
  t = pd.read_csv(root / "rules-report" / "tested.csv")
  t = t[(t.span == "beyond 14d") & (t.rule == "white-or-rays")]
  same = t[(t.fit == "cvi") & (t.against == WHITE)]
  same = same[same.data.isin(DATA) & same.design.isin(CHAIN)].change
  # "within x%" in the text, so both are rounded up
  put("TestedWhiteSecond", math.ceil(1000 * same.abs().max()) / 10, 1)
  t = t[t.fit == "lscw"].set_index(["against", "data", "design"])
  days = pd.read_csv(root / "rules-report" / "tested_days.csv")
  days = days[days.clock == "trading"]
  second = days[days.fit == "cvi"].set_index(["data", "design"])
  days = days[days.fit == "lscw"].set_index(["data", "design"])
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
    pct(f"DaysWhiteCycleMost{fit}", few["cycle"].max())
    pct(f"DaysWhiteSparseMost{fit}", few[[*SPARSE]].max().max())
    pct(f"DaysWhiteMonthlyMost{fit}", few["monthlies"].max())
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
  points of volatility (rules_log.py)."""
  t = pd.read_csv(root / "rules-log/falls.csv").set_index("design")
  stocks = t[t.data == "stocks"].iloc[0]
  t = t[t.data.isin([*SPX, *LATE, *INDEXES])]
  every, few = t.loc[["all"]], t.loc[["cycle", "thin-0.4"]]
  other = pd.read_csv(root / "rules-log/falls_cvi.csv").set_index("design")
  other = other[other.data.isin([*SPX, *LATE, *INDEXES])]
  put("FallsMedianSecond", other.loc["all"].any_median.max(), 3)
  v = other.loc[["cycle", "thin-0.4"]].any_median
  put("FallsFewMedianSecond", v.max(), 1)
  put(
    "FallsFewSecond",
    other.loc[["all", "cycle", "thin-0.4"]].inner_max.max(),
    2,
  )
  notes.append(
    "falls of White's rule with the second fit: above half the spread "
    f"{(other.above * other.inner).sum():.0f}, forced {other.forced.sum()}"
  )
  # Three pairs of RUT have quotes out of line or a gap (protocol.md, point 16).
  says(
    not (other.above > 0).any() and other.forced.sum() <= 3,
    "5.4: with the second fit no fall is larger than half the spread, and the "
    "quotes force almost none",
  )
  put("FallsFew", max(every.inner_max.max(), few.inner_max.max()), 2)
  put("FallsMedian", every.any_median.max(), 3)
  put("FallsFewMedian", few.any_median.max(), 1)
  put("FallsStock", stocks.inner_max, 1)
  put("FallsStockMedian", stocks.inner_median, 2)
  pct("FallsShareIndex", every.inner.sum() / every.pairs.sum(), digits=1)
  says(
    not (t.above > 0).any(),
    "5.4: no fall of White's rule on an index is larger than half the spread",
  )
  # One pair of RUT has a single quote out of line (protocol.md, point 15).
  says(
    t.forced.sum() <= 1 and stocks.forced == 0,
    f"5.4 and 5.5: the quotes force {t.forced.sum()} falls on the indexes "
    f"and {stocks.forced} on the stocks",
  )


def intervals(m):
  """Supplement: rays against the closest rules that exclude arbitrage."""

  def cells(ds, d):
    free = m[ds]["free"]
    found = [(r, c) for (at, r), c in free.items() if at == d]
    for r, c in found:
      says(
        c["change_hi95"] < 0 or d not in SPARSE,
        f"supplement: on every sparse chain the interval is below zero "
        f"({ds} {d} {r})",
      )
      if ds in SPX and d == "monthlies" and r != "rays-variance":
        says(
          c["change_lo95"] > 0,
          f"supplement: on the monthly chains of SPX the interval is above "
          f"zero ({ds} {r})",
        )
      if c["change_lo95"] <= 0 <= c["change_hi95"]:
        notes.append(f"interval contains zero: {ds} {d} {r}")
    return [interval(c) for _, c in found]

  return by_market(cells)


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
  c = t.loc[["one weight per expiry", "CVI", "no fit"]].reset_index()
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
      (x.change_lo95 > 0) == (name == "RutYearMonthly"),
      f"5.2: only the first interval of 2023 excludes zero ({at})",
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
      put(f"LocalPoints{name}{CH[d]}", t.loc[("spx-2026", d), c], 2)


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
  pct("ShortLog", (1 - few["rays-log"] / few.rays).max())
  put(
    "ShortLogWhite",
    np.ceil(100 * (few["rays-log"] / few[WHITE] - 1).abs().max()),
  )
  free = pd.concat([1 - few[c] / few.rays for c in ("normal", "quantiles")])
  pct("ShortFree", free.max())
  says(
    free.min() > 0 and (few[WHITE] < few.rays).all(),
    "5.5: White's rule, normal volatility and equal probability are closer "
    "than rays within two weeks",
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
  f = [("fit", "=", "lscw"), ("design", "=", "one-out"), ("rule", "=", rr.RULE)]
  path = root / "rules-spx-2026" / "errors.parquet"
  x = pq.read_table(path, columns=COLS, filters=f).to_pandas()
  c = rr.clocks(x[x["T"] * 365 <= rr.SHORT])
  put("ClockCalendar", c["calendar"], 2)
  put("ClockTrading", c["trading"], 2)


# The rows of the table on the levels: those of the claims, and the monthly
# expiries.
LEVELS = {
  ("before", "next"): ("Before results", "second hidden"),
  ("before", "ends"): ("", "first and last kept"),
  ("before", "monthly"): ("", "monthly kept"),
  ("ordinary", "next"): ("Ordinary days", "second hidden"),
  ("ordinary", "ends"): ("", "first and last kept"),
  ("ordinary", "monthly"): ("", "monthly kept"),
}


def single_stocks(root):
  """5.5: the test that was fixed, which gives every rule the hidden expiry's
  own volatility at the money, and the complete rules."""
  x = pd.read_parquet(root / "stocks" / "errors.parquet")
  g = pd.read_parquet(root / "stocks" / "gaps.parquet")
  over = g[g.reach > 24]
  says(
    {*over.fit} <= {"cvi"}
    and (over.g_rays > -1e-9).all()
    and not over.reach_quoted.max() >= 24,
    "2.3: smiles over 24 are of the second fit, far beyond the quotes, and "
    "their averages have no arbitrage",
  )
  notes.append(
    "stocks over 24: largest value on quoted rays "
    f"{over.reach_quoted.max():.2f}"
  )
  put("ReachStock", g[g.fit == "cvi"].reach.max(), 1)
  says(over.empty, "2.3: all pairs of stock smiles satisfy the condition")
  x = x[x.fit == "lscw"]
  put("StockAnn", x.announcement.nunique())
  put("StockNames", x.symbol.nunique())
  for w, name in (("before", "Before"), ("ordinary", "Ordinary")):
    t = x[(x.window == w) & (x.design == "next")]
    put(f"Stock{name}", len(t.drop_duplicates(["announcement", "day"])))
  others = []
  for (w, d), name in STOCKS.items():
    t = x[(x.window == w) & (x.design == d)]
    pct(name, -st.compare(t).get("change", math.nan))
    if w == "before":
      rest = st.compare(t[t.symbol != "TSLA"])
      pct(f"{name}Rest", -rest.get("change", math.nan))
      day = st.daily(t)
      e = {r: day[r].mean() for r in ("rays-variance", "normal", "quantiles")}
      e = {r: 1 - v / day["rays"].mean() for r, v in e.items()}
      others += e.values()
      notes.append(
        f"stocks {name}: other rules that exclude arbitrage, from rays: "
        + ", ".join(f"{r} {-100 * v:+.1f}%" for r, v in e.items())
      )
  span("BeforeOther", others)
  # with the linear level and without Tesla
  rest = x[(x.window == "before") & (x.symbol != "TSLA")]
  rest = [
    -st.compare(rest[rest.design == d], value="err")["change"]
    for d in ("next", "ends", "monthly")
  ]
  span("LinearRest", rest)
  # with levels that can be computed
  f = pd.read_csv(root / "stocks" / "levels.csv")
  f = f[f.fit == "lscw"].set_index(["window", "design", "level"]).sort_index()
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
  f = pd.read_csv(root / "stocks" / "local.csv").set_index(["level", "window"])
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
  for window, name in (("before", "Before"), ("ordinary", "Ordinary")):
    pct(f"LocalStock{name}", f.loc[("linear", window), "change"])
  pct("LocalStockPower", f.loc[("usual", "before"), "change"])
  says(
    f.change_lo95.xs("before", level="window").min() > 0
    and f.change_lo95.xs("ordinary", level="window").max() < 0,
    "5.5: the local volatility along rays is farther before announcements, and "
    "on ordinary days the intervals contain zero",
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
    for fit in ("lscw", "lscw-otm"):
      r = t.loc[(window, fit)]
      cells += [cell(r.base), cell(r.rays), interval(r)]
    n = t.loc[(window, "lscw"), "snapshots"]
    yield row(name, "monthly kept", f"{n:,.0f}", *cells)


def white_on_stocks(root):
  """5.5: the pairs of smiles of single stocks on which the total variance of
  White's rule falls between quoted strikes (rules_log.py, point 14 of the
  protocol)."""
  w = pd.read_csv(root / "rules-log/stocks_windows.csv").set_index("window")
  at = ["symbol", "day", "T0", "T1"]
  g = pd.read_parquet(
    root / "stocks" / "gaps.parquet",
    columns=[*at, "window", "fit", "growth_inner_white"],
    filters=[("fit", "=", "cvi")],
  )
  g = g.sort_values("growth_inner_white").drop_duplicates(at)
  bad = g.growth_inner_white < -1e-9
  pct("WhiteStockSecond", bad.mean())
  bad = bad.groupby(g.window).mean()
  says(
    abs(bad["before"] - bad["ordinary"]) < 0.01,
    "5.5: with the second fit White's rule fails about as often on ordinary "
    f"days ({bad.to_dict()})",
  )
  side = pd.read_csv(root / "rules-log/stocks_sides.csv")
  side = side.groupby("side")[["fail", "otm", "both"]].sum()
  put("WhiteStockBelow", side.fail["below"])
  put("WhiteStockBelowOtm", side.otm["below"])
  put("WhiteStockBelowBoth", side.both["below"])
  put("WhiteStockAbove", side.otm["above"])
  put("WhiteStockAboveBoth", side.both["above"])
  put("WhiteStockFail", w.fail.sum())
  put("WhiteStockFailBefore", w.fail["before"])
  g = pd.read_parquet(root / "rules-log-stocks.parquet")
  g = g.sort_values("growth").drop_duplicates(at)
  put("WhiteStockHalf", (g.fall.gt(0) & g.half.notna()).sum())
  pct("WhiteStockShare", w.fail.sum() / w.pairs.sum())
  says(
    w.fail["before"] > 0.95 * w.fail.sum(),
    "5.5: with the first fit nearly all failures of White's rule are before "
    "announcements",
  )


def products(root):
  """Section 6 and 5.1: rules_money.py on the S&P 500 in 2026."""
  t = pd.read_csv(root / "rules-money-spx-2026.csv").set_index(
    ["design", "product", "z"]
  )
  t = t.loc["thin-0.4"]
  put("HalfSpread", t.loc[("forward", 0), "half"], 1)
  put("SwapHalf", t.loc[("variance", 0), "half"], 2)
  put("Swap", t.loc[("variance", 0), "size"], 2)


def full_chains(m):
  """Supplement: all rules on the full chains, one row for each rule."""
  names = {
    "rays": "$V$ & $k/V$",
    "rays-variance": "$V^2$ & $k/V$",
    "normal": "normal volatility & $(K-F)/B$",
    "quantiles": "strikes & probability",
    "diffusion": r"\multicolumn{2}{@{}l}{local volatility constant in time}",
    "implicit": r"\multicolumn{2}{@{}l}{one implicit step}",
    "bass": r"\multicolumn{2}{@{}l}{Bass construction}",
    "blend": "call prices & $k$",
    "": "",
    "usual": "$V^2$, linear in time & $k$",
    "strike": "$V^2$ & $k$",
    WHITE: r"$\log V^2$ & $k/\sqrt T$",
    "d1": "$V$ & $d_1$",
    "d2": "$V$ & $d_2$",
    "shape": "$V^2/V(0)^2$ & $k/V(0)$",
    "rays-log": r"$\log V$ & $k/V$",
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
      m[ds]["days_cvi"] = days
  gaps = {
    ds: pd.read_parquet(root / f"rules-{ds}" / "gaps.parquet")
    for ds in (*DATA, *OTHERS)
  }
  tables["samples"] = samples(root)
  comparisons(m)
  confidence_sets(m)
  cost(m)
  expiries_near(m)
  violations(gaps)
  surfaces(gaps)
  with_test(root)
  condition(root)
  falls(root)
  maturities(root, m)
  tables["intervals"] = intervals(m)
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
    text[name] = rows.replace("nothing hidden", "all expiries")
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
