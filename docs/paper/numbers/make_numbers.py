"""Every number of Sections 4 to 6 of the article, and the rows of its tables.

  make paper-numbers RESULTS=DIR
  python -B docs/paper/numbers/make_numbers.py RESULTS [--out DIR]

It needs the evaluation code, experiments.benchmark, on the path. RESULTS is the
folder of one complete run: every data set in rules-DATASET/, the tables of
`bench rules-report` in rules-report/, the products in rules-money-spx-2026.csv,
the single stocks with their report in stocks/, and in tables/ the rows that
both reports write with --tex (rules_tex.py). The program names what is missing
and stops. The errors, the means over days and the bootstrap by weeks are those
of rules_report.py.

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
no longer hold (`says`) after writing the files, and fails.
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
# The other data sets: only their pairs of neighboring smiles are read here.
OTHERS = ("spx-dev", "spx-test", "btc-test", "eth-test", "crypto-dev")
CHAIN = {
  "cycle": "cycle",
  "monthlies": "monthly",
  "thin-0.4": "$2.2$",
  "thin-0.8": "$5$",
}
CH = {
  "one-out": "Full",
  "cycle": "Cycle",
  "monthlies": "Mon",
  "thin-0.4": "Two",
  "thin-0.8": "Five",
}
SPARSE = ("thin-0.4", "thin-0.8")
# The chains of each data set in Table 4.
SURFACES = {
  "spx-2026": ("all", "cycle", *SPARSE),
  "spx-test": ("all", "thin-0.4"),
  "spx-dev": ("all", "thin-0.4"),
  "spx-2023-24": ("all", "cycle", "thin-0.4"),
  "ndx": ("all", "cycle", "thin-0.4"),
  "rut": ("all", "cycle", "thin-0.4"),
  "btc-2022-24": ("all", *SPARSE),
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
  "vol_own",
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
)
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


def span(name, values):
  """The least and the largest of some changes, in percent."""
  pct(name + "Lo", min(values))
  pct(name + "Hi", max(values))


def needed(rows):
  """The files of RESULTS that this program reads."""
  return [
    *(f"rules-{ds}/{t}.parquet" for ds in DATA for t in ("errors", "smiles")),
    *(f"rules-{ds}/gaps.parquet" for ds in (*DATA, *OTHERS)),
    *(f"rules-report/{t}.csv" for t in ("sample", "exponents", "local_rules")),
    "rules-money-spx-2026.csv",
    *(f"stocks/{t}" for t in ("errors.parquet", "gaps.parquet", "levels.csv")),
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
  for ds in (*DATA, *OTHERS):
    check(f"rules-{ds}/gaps.parquet", parts, SURFACES.get(ds, ()))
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
  return (
    f"% Results {total.hexdigest()[:12]} ({root.name}), evaluation code "
    f"{commit}. Written by numbers/make_numbers.py, do not edit."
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
    out["skewfar"] = rr.skews(x[x.beyond].assign(maturity="far"), s)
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


def by_market(cells):
  """Rows: market and chain, those that a market has. `cells` gives the other
  cells of a row."""
  for i, (ds, (label, _)) in enumerate(DATA.items()):
    if i:
      yield r"\addlinespace[2pt]"
    for d, chain in CHAIN.items():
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
  says(
    all(
      ratio(ds, d, "rays-variance") > 1
      for ds in DATA
      for d in CHAIN
      if d in m[ds]["err"].index
    ),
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
  span("MonNdx", [ratio("ndx", "monthlies", r) - 1 for r in both])

  # 5.3, against the usual rule and the same level at equal strike
  for name, sets in (("Spx", SPX), ("Index", INDEXES), ("Coin", COINS)):
    span("Usual" + name, [gain(ds, d, "usual") for ds in sets for d in SPARSE])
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
  span("CoinLevel", [1 - ratio(*k, "strike", "usual") for k in every])
  span("CoinRays", [gain(*k, "same") for k in every])
  one = [(ds, d) for ds in SPX for d in SPARSE]
  for name, v in (
    ("SpxLevel", [1 - ratio(*k, "strike", "usual") for k in one]),
    ("SpxRays", [gain(*k, "linear") for k in one]),
  ):
    pct(name + "Best", max(v))
    pct(name + "Worst", -min(v))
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
  best, worst = max(close, key=close.get), min(close, key=close.get)
  notes.append(f"closest and farthest: {best}, {worst}")
  put("LogCloser", n["rays-log"])
  put("SparseRows", len(sparse))
  put("ScaledCloser", n[WHITE] + n["shape"])
  put("ScaledRows", 2 * len(sparse))
  pct("LogBest", max(v for (_, r), v in close.items() if r == "rays-log"))
  pct("CloseBest", close[best])
  pct("CloseWorst", -close[worst])
  coin = [v for (k, _), v in close.items() if k[0] in COINS]
  put("CloseCoin", np.ceil(100 * max(abs(v) for v in coin)))
  notes.append(f"the same on the coins: {-max(coin):+.3f} to {-min(coin):+.3f}")
  delta = [v for (_, r), v in close.items() if r in ("d1", "d2")]
  pct("DeltaBest", max(delta))
  pct("DeltaWorst", -min(delta))
  # 5.1, the claims that failed
  pct("FirstTwo", -gain("spx-2023-24", "thin-0.4", "linear"))
  pct("FirstFive", -gain("spx-2023-24", "thin-0.8", "linear"))
  put("RutFull", m["rut"]["full"]["usual"]["diff"], 4)
  # Section 4, the level
  for d, digits in (("one-out", 2), ("thin-0.8", 1)):
    r = m["spx-2026"]["level"].loc[(d, True)]
    put(f"LevelLinear{CH[d]}", r.linear, digits)
    put(f"LevelPower{CH[d]}", r.power, digits)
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
  put("Smiles", len(g))
  for r, name in {
    "rays": "",
    "strike": "Usual",
    "d1": "DOne",
    "d2": "DTwo",
    "shape": "Shape",
    "rays-log": "Log",
  }.items():
    bad = g[g[f"g_{r}"] < -1e-9]
    inside = bad[bad[f"quoted_{r}"].astype(bool)]
    if not name:
      says(not len(bad), "5.3: averages along rays never fail")
      continue
    put(f"Bad{name}", len(bad.drop_duplicates(key)))
    put(f"Quoted{name}", len(inside.drop_duplicates(key)))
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
  has one surface for each of the three cycles and counts with the share of them
  that fail, as its error is their mean."""
  chains = {
    "all": "all expiries",
    "cycle": "cycle",
    "thin-0.4": "factor $2.2$",
    "thin-0.8": "factor $5$",
  }
  labels = {ds: label for ds, (label, _) in DATA.items()} | {
    "spx-test": r"SPX, July--Dec.\ 2025",
    "spx-dev": "SPX, Jan.--June 2025",
  }
  share, lines = {}, []
  for ds, designs in SURFACES.items():
    if lines:
      lines.append(r"\addlinespace[2pt]")
    g, label = gaps[ds], labels[ds]
    g = rr.cycles(g[(g.fit == "lscw") & (g.clock == rr.main_clock(g))])
    for design in designs:
      y, cells = g[g.design == design], []
      for r in CHECKED:
        each = [
          bad.groupby([y.snapshot, y.part]).any().groupby("snapshot").mean()
          for bad in (fails(y, r), fails(y, r, INSIDE))
        ]
        v = share[ds, design, r] = [100 * t.mean() for t in each]
        first = "$<1$" if 0 < v[0] < 0.5 else f"{v[0]:.0f}"
        cells.append(f"{first} ({v[1]:.0f})" if v[0] else "0")
      lines.append(row(label, chains[design], *cells))
      label = ""
      notes.append(f"surfaces {ds} {design}: {len(each[0])} days")
  tables["surfaces"] = lines
  for ds, start in (("spx-2026", "Days"), ("btc-2022-24", "DaysBtc")):
    for name, r in {
      "White": WHITE,
      "Shape": "shape",
      "DTwo": "d2",
      "DOne": "d1",
    }.items():
      for design in SURFACES[ds]:
        at = f"{start}{name}{CH.get(design, 'All')}"
        put(at, share[ds, design, r][0])
        put(f"{at}Quoted", share[ds, design, r][1])
  # White's rule between all expiries
  every = {ds: share[ds, "all", WHITE] for ds in SURFACES}
  spx = [every[ds] for ds in ("spx-dev", "spx-test", "spx-2026")]
  for name, v in zip(("", "Quoted"), zip(*spx)):
    put(f"DaysWhiteSpx{name}Lo", min(v))
    put(f"DaysWhiteSpx{name}Hi", max(v))
  others = [every[ds][0] for ds in ("spx-2023-24", *INDEXES)]
  for ds, v in zip(("spx-2023-24", *INDEXES), others):
    put(f"DaysWhite{KEY[ds]}All", v)
  put("DaysWhiteOtherLo", min(others))
  put("DaysWhiteOtherHi", max(others))
  put("DaysWhiteCoins", max(every[ds][0] for ds in COINS))
  says(
    max(every, key=lambda ds: every[ds][0]) == "spx-2026",
    "5.3: SPX in 2026 is the worst sample for White's rule",
  )
  for r, name in {"rays": "rays", "strike": "the usual rule"}.items():
    bad = [k[:2] for k, v in share.items() if k[2] == r and v[0]]
    says(not bad, f"5.3: no failures of {name} in Table 4 (but {bad})")
  logs = {k[:2]: v for k, v in share.items() if k[2] == "rays-log" and v[0]}
  notes.append(f"days with arbitrage, log V: {logs}")
  says(
    all(v[0] < 0.5 and v[1] == 0 for v in logs.values()),
    "5.3: averages of log V fail on nearly no day, and beyond the quotes",
  )
  # the pairs of the first row
  g = gaps["spx-2026"]
  g = g[(g.fit == "lscw") & (g.clock == rr.main_clock(g)) & (g.design == "all")]
  assert not g.duplicated(["snapshot", "T0", "T1"]).any()
  for name, r in (("White", WHITE), ("Shape", "shape")):
    y = fails(g, r)
    pct(f"PairShare{name}", y.mean())
    notes.append(
      f"pairs with all expiries kept, first fit, SPX 2026, {r}: "
      f"{y.sum()} of {len(y)}"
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
  for d in SPARSE:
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
      r"\multicolumn{5}{@{}l}{\emph{Listed expiries spaced by a factor "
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
  put("GammaShort", q["gamma"].g[classes[0]], 1)
  put("GammaLong", q["gamma"].g[classes[-1]], 1)
  old = m["spx-2023-24"]["gamma"].g
  put("GammaOldShort", old[classes[0]], 1)
  put("GammaOldMid", old[classes[1]], 1)
  e = pd.read_csv(root / "rules-report" / "exponents.csv")
  e = e[e.maturity == classes[0]].set_index("data").g
  e = e[["spx-dev", "spx-2023-24", "spx-test"]]
  put("GammaShortLo", e.min(), 1)
  put("GammaShortHi", e.max(), 1)
  for ds in ("spx-2026", *COINS):
    r = m[ds]["lines"]
    digits = 1 if ds == "spx-2026" else 0
    put(f"LineRays{KEY[ds]}", r.rays, digits)
    put(f"LineStrike{KEY[ds]}", r.strike, digits)
    pct(f"LineDays{KEY[ds]}", r.closer)
  short = {
    (ds, d): m[ds]["maturity"].loc[(d, classes[0])]
    for ds in (*SPX, *INDEXES)
    for d in SPARSE
  }
  for ds in SPX:
    for d in SPARSE:
      size = m[ds]["skewfar"].loc[(d, "far")]
      put(f"Skew{KEY[ds]}{CH[d]}Strike", size.strike_size)
      put(f"Skew{KEY[ds]}{CH[d]}Rays", size.rays_size)
      e = short[ds, d]
      pct(f"Short{KEY[ds]}{CH[d]}", e.rays / e.strike - 1)
  long = [q["maturity"].loc[(d, c)] for d in SPARSE for c in classes[2:]]
  span("LongSame", [1 - r.rays / r.strike for r in long])
  span("LongUsual", [1 - r.rays / r.usual for r in long])
  closer = [
    1 - r[c] / r.rays for r in short.values() for c in ("normal", "quantiles")
  ]
  pct("ShortFreeHi", max(closer))
  says(
    min(closer) > 0,
    "5.2: normal volatility and equal probability are closer within two weeks",
    "ShortFreeHi",
  )
  # the clock on the full chains: trading against calendar time
  f = [("fit", "=", "lscw"), ("design", "=", "one-out"), ("rule", "=", rr.RULE)]
  for ds in ("spx-2026", *COINS):
    path = root / f"rules-{ds}" / "errors.parquet"
    x = pq.read_table(path, columns=COLS, filters=f).to_pandas()
    x = x[x["T"] * 365 <= rr.SHORT]
    if ds == "spx-2026":
      c = rr.clocks(x)
      put("ClockCalendar", c["calendar"], 2)
      put("ClockTrading", c["trading"], 2)
    else:
      pct(f"Weekend{KEY[ds]}", -rr.clocks(x, "power")["change"])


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
  put("StockPairs", (g.fit == "cvi").sum())
  put("StockOver", len(over))
  x = x[x.fit == "lscw"]
  put("StockAnn", x.announcement.nunique())
  put("StockNames", x.symbol.nunique())
  for w, name in (("before", "Before"), ("ordinary", "Ordinary")):
    t = x[(x.window == w) & (x.design == "next")]
    put(f"Stock{name}", len(t.drop_duplicates(["announcement", "day"])))
  others = []
  for (w, d), name in STOCKS.items():
    t = x[(x.window == w) & (x.design == d)]
    for part, y in (("", t), ("Rest", t[t.symbol != "TSLA"])):
      pct(name + part, -st.compare(y).get("change", math.nan))
    day = st.daily(t)
    gain = (day["strike"] - day["rays"]).dropna()
    tesla = gain.index.get_level_values("announcement").str.startswith("TSLA")
    pct(f"{name}Tesla", gain[tesla].sum() / gain.sum())
    if w == "before":
      e = {r: day[r].mean() for r in ("rays-variance", "normal", "quantiles")}
      e = {r: 1 - v / day["rays"].mean() for r, v in e.items()}
      others += e.values()
      notes.append(
        f"stocks {name}: other rules that exclude arbitrage, from rays: "
        + ", ".join(f"{r} {-100 * v:+.1f}%" for r, v in e.items())
      )
  span("BeforeOther", others)
  # with levels that can be computed
  f = pd.read_csv(root / "stocks" / "levels.csv")
  f = f[f.fit == "lscw"].set_index(["window", "design", "level"]).sort_index()
  # where the text says that averages along rays are farther
  farther = {
    ("Complete", "BeforeNext"),
    ("Complete", "BeforeEnds"),
    ("Complete", "Across"),
    ("Linear", "Across"),
  }
  for at, name in (STOCKS | {("before", "across"): "Across"}).items():
    for level, kind in (("usual", "Complete"), ("linear", "Linear")):
      c = f.loc[(*at, level)]
      pct(kind + name, c.change if (kind, name) in farther else -c.change)
      pct(f"{kind}{name}Low", c.change_lo95, sign=True)
      pct(f"{kind}{name}High", c.change_hi95, sign=True)
    c = f.loc[(*at, "usual")]
    put(f"{name}Usual", c.base, 3)
    put(f"{name}Rays", c.rays, 3)
  c = f.loc[("before", "ends", "usual")]
  put("EventTimes", c.rays / c.base, 1)
  lines = []
  for (w, d), start in zip(
    STOCKS,
    (
      ("Before results", "second expiry hidden"),
      ("", "first and last kept"),
      ("Ordinary days", "second expiry hidden"),
      ("", "first and last kept"),
    ),
  ):
    r = f.loc[(w, d)]
    levels = r.loc[["linear", "power", "own"], ["base", "rays"]]
    changes = (interval(r.loc[v]) for v in ("linear", "usual"))
    lines.append(row(*start, *map(cell, levels.to_numpy().ravel()), *changes))
  tables["stocks-levels"] = lines


def products(root):
  """Section 6 and 5.1: rules_money.py on the S&P 500 in 2026."""
  t = pd.read_csv(root / "rules-money-spx-2026.csv").set_index(
    ["design", "product", "z"]
  )
  t = t.loc["thin-0.4"]
  put("HalfSpread", t.loc[("forward", 0), "half"], 1)
  put("SwapHalf", t.loc[("variance", 0), "half"], 2)
  put("Swap", t.loc[("variance", 0), "size"], 2)
  put("LocalBelow", t.loc[("local", -2), "size"], 1)
  put("LocalAbove", t.loc[("local", 2), "size"], 1)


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
  maturities(root, m)
  tables["intervals"] = intervals(m)
  local(root)
  single_stocks(root)
  products(root)
  tables["rules-full"] = full_chains(m)
  assert {*tables} == {*OWN}
  text = {name: "\n".join(lines) + "\n" for name, lines in tables.items()}
  for name in copied:
    text[name] = (root / "tables" / f"{name}.tex").read_text()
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
    sys.exit("\n  ".join(["the text and the numbers disagree:", *wrong]))


if __name__ == "__main__":
  main()
