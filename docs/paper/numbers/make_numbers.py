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
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
  from experiments.benchmark import rules_report as rr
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
# The chains of each data set in Table 4.
SURFACES = {
  "spx-2026": ("all", "cycle", "thin-0.4"),
  "spx-test": ("all", "cycle"),
  "spx-dev": ("all", "cycle"),
  "spx-2023-24": ("all", "cycle", "thin-0.4"),
  "ndx": ("all", "cycle", "thin-0.4"),
  "rut": ("all", "cycle", "thin-0.4"),
  "btc-2022-24": ("all", "thin-0.4"),
  "eth-2022-24": ("all", "thin-0.4"),
}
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
RULES = {*FREE, *LOOSE} - {"usual"}  # `usual` is `strike` with another level
LABELS = {ds: label for ds, (label, _) in DATA.items()} | {
  "spx-test": r"SPX, July--Dec.\ 2025",
  "spx-dev": "SPX, Jan.--June 2025",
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
# The rules whose averages can have arbitrage, in the order of Table 4.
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
  "free",
  "loose",
  "surfaces",
  "maturity",
  "intervals",
  "rules-full",
  "stocks-levels",
  "tested",
  "robust-cycle",
)
# The reports, and the data sets that are read from them.
STOCK_FALLS = ("stocks_windows", "stocks_theta")
REPORTS = {
  "rules-report/sample.csv": DATA,
  "rules-report/exponents.csv": ("spx-2023-24", *LATE),
  "rules-report/local_rules.csv": DATA,
  "rules-report/tested.csv": (*DATA, *LATE),
  "rules-report/robust.csv": (*SPX, *INDEXES),
  "rules-report/power_far.csv": DATA,
  "rules-report/levels_inside.csv": (*SPX, *INDEXES),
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
    *(f"stocks/{t}.parquet" for t in ("errors", "gaps")),
    *(f"stocks/{t}.csv" for t in ("levels", "tested")),
    *(f"rules-log/{t}.csv" for t in ("falls", *STOCK_FALLS)),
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


def load(root, ds):
  """The errors (LSCW, main clock) and the smiles of a data set."""
  d, f = root / f"rules-{ds}", [("fit", "=", "lscw")]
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


def percent(x):
  """A change in percent with its sign, but zero without one."""
  n = round(100 * x)
  return f"${n:+d}$" if n else "$0$"


def interval(c):
  """A change with its 95% interval."""
  if not math.isfinite(c["change"]):
    return "--"
  ends = (percent(c[f"change_{end}"]) for end in ("lo95", "hi95"))
  return f"{percent(c['change'])} [{', '.join(ends)}]"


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


def samples(m):
  """Table 1, and the days of each market."""
  for ds, (label, period) in DATA.items():
    q = m[ds]
    label = label.partition(",")[0]
    label += r"$^\dagger$" if ds == "spx-2023-24" else ""
    yield row(label, period, f"{q['days']:,.0f}", f"{q['expiries']:.0f}")


def errors(m, rules, last=None):
  """Rows of Tables 2 and 3: the errors of the rules, the smallest in bold.
  With `last`, a last cell with the change from the usual rule."""

  def cells(ds, d):
    if d not in m[ds]["err"].index:
      return None
    r = m[ds]["err"].loc[d, list(rules)].astype(float)
    xs = [cell(v, bold=f"{v:.3f}" == f"{r.min():.3f}") for v in r]
    return xs + ([interval(m[ds]["pairs"].loc[(d, "usual")])] if last else [])

  return by_market(cells)


def comparisons(m):
  """Tables 2 and 3, and the numbers of 5.1 to 5.3 on the six markets."""
  tables["free"] = errors(m, FREE)
  tables["loose"] = errors(m, ("rays", *LOOSE), last=True)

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
          f"5.2: rays have the smallest error on every sparse chain ({ds} {d})",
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
  # 5.2, on the sparse chains: errors above those along rays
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
    pct(f"CycleLinear{KEY[ds]}", -gain(ds, d, "linear"), sign=True)
  for name, rule in (("Usual", "usual"), ("Rays", "rays")):
    v = [m[ds]["vol"].loc[d, rule] for ds, d in cycle]
    put(f"PointsCycle{name}Lo", min(v), 2)
    put(f"PointsCycle{name}Hi", max(v), 2)
  span("MidCycle", [gain(*k, "mid") for k in cycle])
  pct("CycleNew", gain("spx-2026", "cycle", "usual"))
  for ds, d in cycle:
    others = {r: ratio(ds, d, r) - 1 for r in FREE[1:]}
    best = min(others.values())
    pct(f"CycleFree{KEY[ds]}", abs(best))
    if ds == "spx-2023-24":
      pct("CycleProbOld", -others["quantiles"])
    says(
      (best < 0) == (ds == "spx-2023-24")
      or (ds == "rut" and abs(best) < 0.015),
      f"5.2: the closest rule with a guarantee on the cycle ({ds})",
    )
    notes.append(f"cycle, {ds}: closest with a guarantee: {others}")
    scaled = (WHITE, "d1", "d2", "shape", "rays-log")
    others = {r: 1 - ratio(ds, d, r) for r in scaled}
    says(
      ds != "ndx" or max(others.values()) < 0.005,
      "5.3: on the cycle of the Nasdaq-100 no accurate rule is closer",
    )
    pct(f"CycleCost{KEY[ds]}", max(others.values()), sign=True)
    notes.append(f"cycle, {ds}: closer without one: {others}")
  # 5.3, against the usual rule and the same level at equal strike
  for name, sets in (("Spx", SPX), ("Index", INDEXES), ("Coin", COINS)):
    span("Usual" + name, [gain(ds, d, "usual") for ds in sets for d in SPARSE])
  four = [gain(ds, d, "usual") for ds in (*SPX, *INDEXES) for d in SPARSE]
  span("UsualIndexAll", four)
  span("Old", [gain("spx-2023-24", d, "usual") for d in SPARSE])
  span("New", [gain("spx-2026", d, "usual") for d in SPARSE])
  for d in SPARSE:
    v = m["spx-2026"]["vol"].loc[d]
    put(f"PointsUsual{CH[d]}", v.usual, 2)
    put(f"PointsRays{CH[d]}", v.rays, 2)
    pct(f"Mid{CH[d]}", gain("spx-2026", d, "mid"))
  for ds in COINS:
    v = m[ds]["vol"].loc["thin-0.8"]
    put(f"PointsUsual{KEY[ds]}", v.usual, 1)
    put(f"PointsRays{KEY[ds]}", v.rays, 1)
    pct(f"Full{KEY[ds]}", gain(ds, "one-out", "usual"))
    pct(f"CoinFull{KEY[ds]}", -m[ds]["full"]["same"]["change"])
  full = [m[ds]["err"].loc["one-out"] for ds in (*SPX, *INDEXES)]
  put("FullIndex", max(abs(e["usual"] - e["rays"]) for e in full), 3)
  every = [(ds, d) for ds in COINS for d in ("one-out", *SPARSE)]
  span("CoinRays", [gain(*k, "same") for k in every])
  v = [1 - ratio(ds, d, "strike", "usual") for ds in SPX for d in SPARSE]
  pct("SpxLevelBest", max(v))
  pct("SpxLevelWorst", -min(v))
  span("Own", [gain(*k, "own") for k in sparse])
  # 5.3, against the accurate rules without a guarantee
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
    f"{sum(v > 0 for v in logs.values())} of {len(logs)} rows of Table 3"
  )
  best, worst = max(close, key=close.get), min(close, key=close.get)
  notes.append(f"closest and farthest: {best}, {worst}")
  put("ScaledCloser", n[WHITE] + n["shape"])
  put("ScaledRows", 2 * len(sparse))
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
    coin = [v for (ds, _), v in step.items() if ds in COINS]
    span(name, step.values(), sign=True)
    pct(f"{name}LoCoin", min(coin), sign=True)
    pct(f"{name}HiCoin", max(coin), sign=True)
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
  for d in ("one-out", *SPARSE):
    pct(f"Near{CH[d]}", share[d])
  for ds in SPX:
    for d, (a, b) in m[ds]["near"][1].items():
      notes.append(
        f"without expiries within a day of a kept one: {ds} {d} "
        f"{a:+.3f} -> {b:+.3f}"
      )
      says(
        abs(a - b) < 0.02,
        f"5.1: the gain is the same without these expiries ({ds} {d})",
        "NearTwo",
        "NearFive",
      )


def violations(gaps):
  """5.3: distinct pairs of neighboring expiries with a negative density, over
  both fits, all chains and both clocks."""
  g = pd.concat(gaps.values())
  key = ["underlying", "day", "T0", "T1"]
  put("Pairs", len(g.drop_duplicates(key)))
  bad = {
    r: len(g[g[f"g_{r}"] < -1e-9].drop_duplicates(key))
    for r in ("rays", "strike", "rays-log")
  }
  says(not bad["rays"], "5.3: averages along rays never fail")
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


def surfaces(gaps):
  """Table 4: the share of the days on which the surface of a rule has
  arbitrage, with the first fit and the main clock. A day of the chain `cycle`
  has a surface for each of the three cycles, and all of them count, as in
  fallback.days."""
  chains = {
    "all": "all expiries",
    "cycle": "cycle",
    "thin-0.4": "factor $2.2$",
  }
  found, lines, second = {}, [], {}
  for ds, designs in SURFACES.items():
    if lines:
      lines.append(r"\addlinespace[2pt]")
    g, label = gaps[ds], LABELS[ds]
    g = g[g.clock == rr.main_clock(g)]
    y = g[(g.fit == "cvi") & (g.design == "all")]
    second[ds] = [
      bad.groupby(y.snapshot).any().mean()
      for bad in (fails(y, WHITE), fails(y, WHITE, INSIDE))
    ]
    g = rr.cycles(g[g.fit == "lscw"])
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
      notes.append(f"surfaces {ds} {design}: {y.snapshot.nunique()} days")
  tables["surfaces"] = lines
  pct("DaysBtcDTwoTwo", found["btc-2022-24", "thin-0.4", "d2"][0])
  pct("DaysSpxDTwoTwo", found["spx-2026", "thin-0.4", "d2"][0])
  # White's rule between all expiries
  every, quoted = (
    pd.Series({ds: found[ds, "all", WHITE][i] for ds in SURFACES})
    for i in (0, 1)
  )
  span("DaysWhiteSpx", every[["spx-2026", *LATE]])
  span("DaysWhiteSpxQuoted", quoted[["spx-2026", *LATE]])
  for ds in ("spx-2023-24", *INDEXES):
    pct(f"DaysWhite{KEY[ds]}All", every[ds])
  pct("DaysWhiteCoins", every[[*COINS]].max())
  says(
    every.idxmax() == "spx-2026",
    "5.3: SPX in 2026 is the worst sample for White's rule",
  )
  cycle = [found[ds, "cycle", WHITE][0] for ds in SURFACES if ds not in COINS]
  span("DaysWhiteCycle", cycle)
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
  for r, name, most in (
    ("rays", "rays", 0),
    ("strike", "the usual rule", 0.015),
  ):
    bad = [k[:2] for k, v in found.items() if k[2] == r and v[0] > most]
    says(not bad, f"5.3: hardly any failures of {name} in Table 4 (but {bad})")
  logs = {k[:2]: v for k, v in found.items() if k[2] == "rays-log" and v[0]}
  notes.append(f"share of the days with arbitrage, log V: {logs}")
  says(
    all(v[0] < 0.005 and v[1] == 0 for v in logs.values()),
    "5.3: averages of log V fail on nearly no day, and beyond the quotes",
  )
  # the pairs of the first row
  g = gaps["spx-2026"]
  g = g[(g.fit == "lscw") & (g.clock == rr.main_clock(g)) & (g.design == "all")]
  assert not g.duplicated(["snapshot", "T0", "T1"]).any()
  y = fails(g, WHITE)
  pct("PairShareWhite", y.mean())
  notes.append(
    "pairs with all expiries kept, first fit, SPX 2026, on which White's rule "
    f"fails: {y.sum()} of {len(y)}"
  )


def with_test(root):
  """5.3: White's rule where it passes a test between two expiries, and averages
  along rays elsewhere (fallback.py)."""
  t = pd.read_csv(root / "rules-report" / "tested.csv")
  t = t[(t.fit == "lscw") & (t.span == "beyond 14d")]
  t = t[t.rule == "white-or-rays"].set_index(["against", "data", "design"])
  days = pd.read_csv(root / "rules-report" / "tested_days.csv")
  days = days[(days.fit == "lscw") & (days.clock == "trading")]
  days = days.set_index(["data", "design"])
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
  monthly = days.chains_fail.unstack("design").monthlies
  span("DaysWhiteMonthly", monthly[[*SPX, *LATE]])
  few = days.chains_fail.unstack("design").loc[[*SPX, *LATE, *INDEXES]]
  pct("DaysWhiteFew", few[["cycle", *SPARSE]].max().max())
  a, b = (
    r[r.index.isin(DATA, 0) & r.index.isin(CHAIN, 1)].change
    for r in (white, rays)
  )
  pct("TestedWhite", a.abs().max(), digits=1)
  pct("TestedRaysBest", -b.min())
  pct("TestedRaysWorst", b.max())
  nights = days.nights_changed.unstack("design")
  indexes = nights.loc[[*SPX, *LATE, *INDEXES]]
  span("NightsAll", indexes["all"])
  span("NightsCycle", indexes["cycle"])
  span("NightsTwo", indexes["thin-0.4"])
  pct("NightsAllCoin", nights.loc[[*COINS], "all"].max())


def log_condition(root):
  """The shares of the pairs of neighboring smiles that satisfy the condition
  for averages of V along rays, between all expiries, and the one for averages
  of log V, also on the other chains of the tables (rules_log.py)."""
  name = "rules-log/condition.csv"
  t = pd.read_csv(root / name)
  t = t[(t.fit == "lscw") & t.data.isin(REPORTS[name])]
  every = t[t.design == "all"]
  least = every.rays.min()
  pct("CondRaysAll", least)
  says(
    least == 1 or least < 0.995,
    f"\\nCondRaysAll is rounded to 100, but some pairs fail ({least:.5f})",
    "CondRaysAll",
  )
  span("CondLogAll", every["log"])
  chains = t[t.design.isin(CHAIN)]
  span("CondLogSparse", chains["log"])
  says(
    chains.rays.min() == 1,
    "5.3: on the sparse and the monthly chains all pairs satisfy the condition "
    f"for averages of V (the smallest share is {chains.rays.min():.5f})",
  )


def falls(root):
  """How far the total variance of White's rule falls between quoted strikes, in
  points of volatility (rules_log.py)."""
  t = pd.read_csv(root / "rules-log/falls.csv").set_index("design")
  stocks = t[t.data == "stocks"].iloc[0]
  t = t[t.data.isin([*SPX, *LATE, *INDEXES])]
  every, few = t.loc[["all"]], t.loc[["cycle", "thin-0.4"]]
  put("FallsAll", every.inner_max.max(), 2)
  put("FallsFew", few.inner_max.max(), 2)
  put("FallsAny", t.any_max.max(), 1)
  put("FallsMedian", every.any_median.max(), 3)
  put("FallsStock", stocks.inner_median, 2)
  pct("FallsShareIndex", every.inner.sum() / every.pairs.sum(), digits=1)
  half = pd.concat([every, few]).half
  put("FallsHalfLo", half.min(), 1)
  put("FallsHalfHi", every.half.max(), 1)
  says(
    not (t.above > 0).any(),
    "5.3: no fall of White's rule on an index is larger than half the spread",
  )
  # One pair of RUT has a single quote out of line (protocol.md, point 15).
  says(
    t.forced.sum() <= 1 and stocks.forced == 0,
    f"5.3 and 5.5: the quotes force {t.forced.sum()} falls on the indexes "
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
  # typed as losses in the text: the Russell 2000 in 2023
  pct("RutYearCycle", t.loc[("2023", "rut"), "change"])
  every = pd.read_csv(root / "rules-report" / "robust.csv", dtype={"case": str})
  every = every.set_index(["case", "data", "design"]).change
  pct("RutYearMonthly", every.loc[("2023", "rut", "monthlies")])
  says(
    every.loc[("2024", "rut")][["cycle", *SPARSE]].abs().max() < 0.06,
    "5.4: no clear gain on the Russell 2000 in 2024",
  )
  # the rule at equal strike that always excludes arbitrage
  g = pd.read_csv(root / "rules-report" / "power_far.csv")
  g = g[g.data.isin(DATA) & g.design.isin(CHAIN)]
  put("GreaterLo", (g.greater / g.rays).min())
  put("GreaterHi", (g.greater / g.rays).max())
  inside = pd.read_csv(root / "rules-report" / "levels_inside.csv")
  inside = inside.set_index(["data", "design", "level"])
  v = inside.loc[[(ds, "cycle", "usual") for ds in sets]]
  span("InsideUsual", v.strike)
  span("InsideRays", v.rays)


def local(root):
  """5.4: the local volatility of a sparse chain against the full chain's."""
  t = pd.read_csv(root / "rules-report" / "local_rules.csv")
  t = t.set_index(["data", "design"])
  v = t.loc[[(ds, d) for ds in DATA for d in SPARSE]]
  says(
    v.change_hi95.max() < 0,
    "5.4: the local volatility along rays is closer on every sparse chain",
  )
  span("LocalGain", -v.change)
  closer = 1 - v["shape"] / v.rays
  pct("LocalShape", closer.max())
  says(
    closer.min() > 0,
    "5.4: the local volatility of the shape is closer still",
    "LocalShape",
  )
  span("LocalCycle", [-t.loc[(ds, "cycle")].change for ds in (*SPX, *INDEXES)])
  for d in ("cycle", *SPARSE):
    for name, c in (("Usual", "usual"), ("Rays", "rays")):
      put(f"LocalPoints{name}{CH[d]}", t.loc[("spx-2026", d), c], 2)


def maturities(root, m):
  """Table 5 and the numbers of 5.4."""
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
  short = {
    (ds, d): m[ds]["maturity"].loc[(d, classes[0])]
    for ds in (*SPX, *INDEXES)
    for d in SPARSE
  }
  for ds in SPX:
    for d in SPARSE:
      e = short[ds, d]
      pct(f"Short{KEY[ds]}{CH[d]}", e.rays / e.strike - 1)
  # the cycle within two weeks
  both = ("normal", "quantiles")
  rows = [
    m[ds]["maturity"].loc[("cycle", classes[0])] for ds in (*SPX, *INDEXES)
  ]
  span("ShortCycle", [1 - r.rays / r.usual for r in rows])
  span("ShortCycleWhite", [1 - r[WHITE] / r.rays for r in rows])
  span("ShortCycleFree", [1 - r[c] / r.rays for r in rows for c in both])
  pct("ShortCycleOld", rows[0].rays / rows[0].strike - 1)
  pct("ShortCycleSpx", rows[1].rays / rows[1].strike - 1)
  long = [q["maturity"].loc[(d, c)] for d in SPARSE for c in classes[2:]]
  span("LongSame", [1 - r.rays / r.strike for r in long])
  span("LongUsual", [1 - r.rays / r.usual for r in long])
  closer = [
    1 - r[c] / r.rays for r in short.values() for c in ("normal", "quantiles")
  ]
  pct("ShortFreeHi", max(closer))
  scaled = [1 - r[WHITE] / r.rays for r in short.values() if WHITE in r]
  span("ShortWhite", scaled, sign=True)
  says(
    min(closer) > 0,
    "5.2: normal volatility and equal probability are closer within two weeks",
    "ShortFreeHi",
  )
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
    "StockOver",
  )
  notes.append(
    "stocks over 24: largest value on quoted rays "
    f"{over.reach_quoted.max():.2f}"
  )
  put("StockOver", len(over))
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
    r = f.loc[(w, d)]
    levels = r.loc[["linear", "power", "own"], ["base", "rays"]]
    changes = (interval(r.loc[v]) for v in ("linear", "usual"))
    lines.append(row(*start, *map(cell, levels.to_numpy().ravel()), *changes))
  tables["stocks-levels"] = lines
  # White's rule with the test, with the power of time
  t = pd.read_csv(root / "stocks" / "tested.csv")
  t = t[(t.level == "power") & (t.fit == "lscw") & (t.window == "before")]
  t = t[(t.rule == "white-or-rays") & (t.against == rr.RULE)]
  t = t.set_index("design").change[["next", "ends"]]
  span("TestedStockBefore", t, sign=True)


def white_on_stocks(root):
  """5.5: the pairs of smiles of single stocks on which the total variance of
  White's rule falls between quoted strikes, and theta, the growth of the total
  variance at the money (rules_log.py, point 14 of the protocol)."""
  w = pd.read_csv(root / "rules-log/stocks_windows.csv").set_index("window")
  t = pd.read_csv(root / "rules-log/stocks_theta.csv")
  slow = t[t.steep.isin(["<0.1", "0.1-0.25", "0.25-0.5"])]
  slow = slow.groupby("window")[["pairs", "fail"]].sum()
  slow = slow.reindex(w.index, fill_value=0)
  put("WhiteStockPairs", w.pairs.sum())
  put("WhiteStockFail", w.fail.sum())
  put("WhiteStockFailBefore", w.fail["before"])
  pct("WhiteStockShare", w.fail.sum() / w.pairs.sum())
  says(
    2 * w.fail["before"] > w.fail.sum(),
    "5.5: White's rule has most of its failures before announcements",
  )
  pct("WhiteStockSlowBefore", slow.pairs["before"] / w.pairs["before"])
  part = slow.pairs["ordinary"] / w.pairs["ordinary"]
  pct("WhiteStockSlowOrdinary", part, digits=1)
  pct("WhiteStockSlowShare", slow.fail["before"] / w.fail["before"])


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
  gaps = {
    ds: pd.read_parquet(root / f"rules-{ds}" / "gaps.parquet")
    for ds in (*DATA, *OTHERS)
  }
  tables["samples"] = samples(m)
  comparisons(m)
  expiries_near(m)
  violations(gaps)
  surfaces(gaps)
  with_test(root)
  log_condition(root)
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
