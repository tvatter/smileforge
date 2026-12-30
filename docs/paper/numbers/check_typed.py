"""Compare numbers typed in the article and the supplement with their sources.

  make paper-numbers RESULTS=DIR CBOE=DIR
  python -B docs/paper/numbers/check_typed.py RESULTS CBOE

Run it whenever the results change, after make_numbers.py (the first command
does both), and when a sentence with a typed number changes. No other program
sees these numbers: a new run changes the macros and the tables, and leaves what
is typed as it was. It needs the results, so CI cannot run it, and the
evaluation code on the path, as make_numbers.py does.

RESULTS is the folder of a run, as for make_numbers.py. CBOE has the two lists
of Cboe's symbol directory, equity_index_options.csv and weeklys_options.csv.
They are not in the repository. Every line of the output has a passage of the
text, the value of the source, and OK or WRONG. The program fails if one is
wrong or if a passage is no longer in the text; then change the passage here,
too.
"""

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from experiments.benchmark.__main__ import PAPER
from experiments.benchmark.rules_report import finer
from experiments.benchmark.rules_run import MAIN, SECOND

if len(sys.argv) != 3:
  sys.exit("usage: check_typed.py RESULTS CBOE (see its docstring)")
root, cboe = (Path(x).expanduser() for x in sys.argv[1:])
here = Path(__file__).resolve().parents[1]
FILES = {"article": "averaging-smiles.tex", "supplement": "supplement.tex"}
text = {
  n: re.sub(r"\s+", " ", (here / file).read_text()) for n, file in FILES.items()
}
bad = 0


def check(name, passage, ok, source):
  """The passage has to be in the text as typed, and the source has to agree."""
  global bad
  found = passage in text[name]
  good = found and bool(ok)
  bad += not good
  print(
    "OK   " if good else "WRONG",
    name,
    "|",
    passage,
    "| source:",
    source,
    "" if found else "| NOT IN THE TEXT",
  )


def macro(name):
  """The number that make_numbers.py has written for \\nName, as printed."""
  m = re.search(rf"\\newcommand{{\\n{name}}}{{(.*)}}\n", MACROS)
  return m[1].replace("{,}", ",").replace(r"\ensuremath{-}", "-")


WIDER = ("thin-0.4", "thin-0.8")
MACROS = (here / "numbers.tex").read_text()


report = root / "rules-report"

# Cboe's symbol directory (one line of header each)
n = [
  len((cboe / f).read_text(encoding="latin-1").splitlines()) - 1
  for f in ("equity_index_options.csv", "weeklys_options.csv")
]
check(
  "article",
  "listed options on 5,384 underlyings, and only 825 of them",
  n == [5384, 825],
  n,
)

# arithmetic in the article
top = [math.sqrt(24) * 100, math.sqrt(24 * 12) * 100]
check(
  "article",
  "as high as about $490\\%$, and for one in one month about $1{,}700\\%$",
  [round(x, -1) for x in top] == [490, 1700],
  top,
)
check(
  "article",
  "At the money, and with $\\rho=1$, it allows an implied volatility of up "
  "to $490\\%$ at one year",
  round(top[0], -1) == 490,
  top[0],
)
check(
  "article",
  "only where $-kV'/V=599$",
  round(24 / 0.2**2 - 1) == 599,
  24 / 0.2**2 - 1,
)
s = 0.2 * math.sqrt(14 / 365)
check(
  "article",
  "an implied volatility of about $500\\%$",
  abs((24 * s) ** (1 / 3) / math.sqrt(14 / 365) - 5) < 0.05,
  (24 * s) ** (1 / 3) / math.sqrt(14 / 365),
)
r = [(24 * x) ** (1 / 3) for x in (0.01, 0.02, 0.04)]
check(
  "article",
  "The right side is $0.62$ for $\\nu=1\\%$, $0.78$ for $2\\%$ "
  "and $0.99$ for $4\\%$",
  [round(x, 2) for x in r] == [0.62, 0.78, 0.99],
  r,
)
check(
  "article",
  "$e^{0.8}\\approx2.2$, or $e^{1.6}\\approx5$",
  round(math.exp(0.8), 1) == 2.2 and round(math.exp(1.6)) == 5,
  [math.exp(0.8), math.exp(1.6)],
)
g = 1.2
for rule, form, v in (
  ("$\\rho=1$, averages of $V$", "\\gamma(\\gamma-1)", g * (g - 1)),
  ("$\\rho=2$, averages of $V^2$", "\\gamma^2-1", g * g - 1),
  ("local volatility constant in time", "\\gamma^2-4", g * g - 4),
  (
    "averages of call prices",
    "(\\gamma-1)(\\gamma-2)",
    (g - 1) * (g - 2),
  ),
  (
    "averages of $V^2$ at equal strike",
    "\\gamma(\\gamma-2)",
    g * (g - 2),
  ),
  (
    "averages of $V$ at equal $d_1$ or $d_2$",
    "\\gamma(\\gamma-1)",
    g * (g - 1),
  ),
  ("White's rule", "(\\gamma-1)^2", (g - 1) ** 2),
):
  check("article", f"{rule} & ${form}$ & ${v:.2f}$ &", True, v)
check(
  "article",
  "With $\\rho=2$ the error along rays is still smaller than at equal strike "
  "for a constant $\\gamma$ between $0.5$ and about $1.37$",
  round((1 + math.sqrt(3)) / 2, 2) == 1.37,
  (1 + math.sqrt(3)) / 2,
)


# the pair of events of the introduction, from call prices
def smile(events, s):
  def price(K):
    out = 0
    for p, m in events:
      d = (math.log(m / K)) / s + s / 2
      out += p * (m * norm.cdf(d) - K * norm.cdf(d - s))
    return out

  return price


def black(k, v):
  return norm.cdf(-k / v + v / 2) - math.exp(k) * norm.cdf(-k / v - v / 2)


def vol(c, k):
  return brentq(lambda v: black(k, v) - c, 1e-3, 3, xtol=1e-14)


def two(up, down):
  return [
    (down / (up + down), 1 + up),
    (up / (up + down), 1 - down),
  ]


e0, e1 = two(0.05, 0.25), two(0.24, 0.12)
C0 = smile(e0, 0.02)
C1 = smile([(p * q, a * b) for p, a in e0 for q, b in e1], 0.03)


def middle(K):
  k = math.log(K)

  def f(C):
    return vol(C(K), k)

  return black(k, math.sqrt((f(C0) ** 2 + f(C1) ** 2) / 2))


def slope(K, h=2e-5):
  return (middle(K + h) - middle(K - h)) / (2 * h)


prob = slope(0.84) - slope(0.775)
check(
  "article",
  "a probability of $-0.7\\%$ to prices between 77.5\\% and 84\\% "
  "of the forward",
  round(100 * prob, 1) == -0.7,
  prob,
)

# the tables of the three indexes, whose rows the text describes in words
v = pd.read_csv(report / "robust.csv")
v = v[v.design.isin(WIDER) & v.case.ne("other clock")]
check(
  "supplement",
  "With every choice the rays are closer to the quotes than both rules, and no "
  "interval contains zero.",
  v[["change_hi95", "same_hi95"]].max(axis=None) < 0,
  v[["change_hi95", "same_hi95"]].max().to_dict(),
)
v = pd.read_csv(report / "levels.csv")
v = v[v.fit.eq(MAIN)].set_index(["level", "design", "data"]).change
check(
  "supplement",
  "On the monthly chains the rays with the power of time are closer to the "
  "quotes than equal strike and the usual rule on all three indexes. With the "
  "linear level they are farther than the usual rule on the S\\&P~500.",
  max(v["power", "monthlies"].max(), v["usual", "monthlies"].max()) < 0
  and v["linear", "monthlies", "spx"] > 0,
  {k: v[k, "monthlies"].round(3).to_dict() for k in ("linear", "power")},
)
check(
  "supplement",
  "there the rays have the smaller error on every chain of every index",
  len(v["own"]) == 5 * len(PAPER) and v["own"].max() < 0,
  v["own"].max(),
)
v = pd.read_csv(report / "region_far.csv")
v = v[v.design.eq("monthlies")].set_index(["data", "region"])
up = v[v.change > 0]
check(
  "supplement",
  "in all but two of the nine classes: beyond $2.5$ standard deviations on the "
  "S\\&P~500 and within one on the Nasdaq-100 the usual rule is slightly "
  "closer, and both intervals contain zero",
  len(v) == 9
  and {*up.index} == {("spx", "wing"), ("ndx", "core")}
  and up.change_lo95.max() < 0,
  v.change.round(3).to_dict(),
)
v = pd.read_csv(report / "region_far.csv")
v = v[v.design.isin(WIDER)].set_index(["data", "design", "region"])
w = v.change.unstack("region")
z = v.same.unstack("region")
check(
  "supplement",
  "On the S\\&P~500 and the Nasdaq-100 the gain over the usual rule is "
  "greatest within one standard deviation",
  (w.idxmin(axis=1).drop("rut") == "core").all(),
  w.round(2).to_dict("index"),
)
check(
  "supplement",
  "The gain over equal strike grows with the distance from the money",
  ((z.core > z.shoulder) & (z.shoulder > z.wing)).all(),
  z.round(2).to_dict("index"),
)
v = pd.read_csv(report / "lines.csv")
v = v[v.maturity.eq("0-14d")].set_index("data")
check(
  "supplement",
  "Within two weeks both lines fit about equally well, and the second is a "
  "little closer on most days.",
  (v.closer < 0.5).all() and (v.rays / v.strike).between(0.75, 1.33).all(),
  v[["rays", "strike", "closer"]].round(2).to_dict("index"),
)
v = pd.read_csv(report / "main_far.csv").set_index(["data", "design"])
v = v[v.index.isin(WIDER, level="design")]
v = v[["white", "shape"]].div(v.rays, axis=0) - 1
one = ("ndx", "thin-0.4")
check(
  "supplement",
  "Only on the Nasdaq-100 at the factor $2.2$ are they slightly above",
  len(v) == 6
  and v.loc[one].between(0, 0.02).all()
  and (v.drop(one) < 0).all(axis=None),
  v.round(3).to_dict("index"),
)

# the announcements of the single stocks
x = pd.read_parquet(
  root / "stocks" / "errors.parquet",
  columns=["symbol", "announcement"],
  filters=[("fit", "==", MAIN), ("rule", "==", "rays")],
).drop_duplicates()
late = x.announcement.str.contains("2026-").sum()
check(
  "supplement",
  "To the end of 2025 they announced quarterly results 202 times",
  len(x) - late == 202 - 21,
  len(x) - late,
)
check(
  "supplement",
  "The other 19 companies paid no dividend in 2026 either, and announced "
  "results 76 times. This makes \\nStockAnn{} announcements.",
  late == 76 and str(len(x)) == macro("StockAnn") and x.symbol.nunique() == 19,
  [late, len(x), x.symbol.nunique()],
)
v = pd.read_csv(root / "stocks" / "regions.csv")
v = v[v.window.eq("before") & v.design.eq("across")]
v = v.set_index(["fit", "region"]).sort_index()
check(
  "supplement",
  "Beyond, the intervals contain zero. With raw SVI only the calls show this "
  "gain, and beyond $2.5$ equal strike is closer for the options out of the "
  "money.",
  all(
    x.hi95 < 0
    if region == "shoulder" and fit != f"{SECOND}-otm"
    else x.lo95 > 0
    if region == "wing" and fit == f"{SECOND}-otm"
    else x.lo95 < 0 < x.hi95
    for (fit, region), x in v.iterrows()
  ),
  v.change.round(3).to_dict(),
)

# How often the rules fail, and by how much White's rule does: each number over
# the pairs that its sentence names.
PAIR = ["underlying", "day", "T0", "T1"]
g = {
  d: finer(
    pd.read_parquet(root / f"rules-{d}" / "gaps.parquet"),
    root / f"rules-log-{d}.parquet",
  )
  for d in PAPER
}
every = pd.concat(g.values())
stocks = pd.read_parquet(root / "stocks" / "gaps.parquet")
check(
  "article",
  "So on these rays all smiles satisfy \\eqref{eq:condition} for every "
  "$\\rho\\ge1$",
  every.ok_quoted.all()
  and stocks.ok_quoted.all()
  and max(every.reach_quoted.max(), stocks.reach_quoted.max()) < 24,
  [len(every), len(stocks)],
)
low = {
  r: every[(every[[c for c in every if c in names]] < -1e-9).any(axis=1)]
  for r, names in {
    "usual": ["inner_strike", "growth_inner_strike"],
    "delta": [f"{x}inner_{r}" for x in ("", "growth_") for r in ("d1", "d2")],
  }.items()
}
v = {r: len(t.drop_duplicates(PAIR)) for r, t in low.items()}
n = len(every.drop_duplicates(PAIR))
right = f"{n:,}" == macro("Pairs") and str(v["usual"]) == macro("BadUsual")
check(
  "article",
  "On market smiles it is rare: between the quotes, we found it for "
  "\\nBadUsual{} of the \\nPairs{} pairs of neighboring smiles",
  right,
  [n, v],
)
check(
  "article",
  "the usual rule fails for \\nBadUsual{}, all with CVI, and averages at equal "
  "delta for \\nBadDelta{}, with at least one of the two fits",
  right
  and {*low["usual"].fit} == {MAIN}
  and str(v["delta"]) == macro("BadDelta"),
  {r: t.groupby("fit").size().to_dict() for r, t in low.items()},
)
log = {
  d: pd.read_parquet(root / f"rules-log-{d}.parquet")
  for d in (*PAPER, "stocks")
}
x = pd.concat({d: log[d] for d in PAPER}, names=["data"])
falls = x[x.growth < -1e-9]
v = 100 * falls.fall.max()
check(
  "article",
  "On all chains of the indexes and with either fit, the implied volatility at "
  "the later date is at most \\nFallsMost{} basis points too low, and always "
  "by less than half the bid--ask spread at the same place",
  f"{v:.0f}" == macro("FallsMost") and not (falls.fall >= falls.half).any(),
  [v, (falls.fall / falls.half).max()],
)
v = 100 * falls.groupby("fit").fall.max()
check(
  "supplement",
  "Over all chains the largest fall is \\nFallsLargest{} basis points with CVI "
  "and \\nFallsLargestSecond{} with raw SVI",
  f"{v[MAIN]:.0f}" == macro("FallsLargest")
  and f"{v[SECOND]:.0f}" == macro("FallsLargestSecond"),
  v.to_dict(),
)
v = x[x.design.eq("all") & x.clock.eq("trading")]
v = 100 * v.growth.lt(-1e-9).groupby(v.fit).mean()
check(
  "article",
  "Between all expiries of the indexes these numbers are \\nFallsShareIndex\\% "
  "and \\nFallsShareIndexSecond\\%",
  f"{v[MAIN]:.1f}" == macro("FallsShareIndex")
  and f"{v[SECOND]:.1f}" == macro("FallsShareIndexSecond"),
  v.to_dict(),
)
# before announcements against ordinary days, drawn by announcement
own = log["stocks"].sort_values("growth")
own = own.drop_duplicates(["symbol", "day", "T0", "T1", "fit"])
v = {}
for fit, t in own.assign(bad=own.growth < -1e-9).groupby("fit"):
  t = t.groupby(["window", "announcement"]).bad.agg(["sum", "size"])
  draw, at = np.random.default_rng(1), []
  for window in ("before", "ordinary"):
    y = t.loc[window].to_numpy()
    y = y[draw.integers(len(y), size=(2000, len(y)))].sum(1)
    at.append(100 * y[:, 0] / y[:, 1])
  v[fit] = np.percentile(at[0] - at[1], [2.5, 97.5]).round(1).tolist()
check(
  "supplement",
  "With raw SVI an announcement makes the failures more likely",
  v[SECOND][0] > 0,
  v,
)
check(
  "supplement",
  "With CVI the difference is small",
  max(map(abs, v[MAIN])) < 3,
  v,
)
# products, in points of volatility or of probability, on both chains
v = pd.read_csv(root / "rules-money-spx.csv")
v = v.set_index(["design", "product", "z"])
v = v[~v.index.get_level_values("z").isin([-1, 1]) | v.half.gt(1)]
full, thin = (v.xs(d, level="design") for d in ("one-out", "thin-0.4"))
one = thin.xs("digital", level="product")["size"]
swap = thin.xs("variance", level="product")
check(
  "supplement",
  "Averages of call prices move a variance swap by more than half its spread. "
  "For a digital call the usual rule and averages along rays differ on average "
  "by at most $\\nDigital$ percentage points, and for a variance swap by less "
  "than half its spread.",
  (swap.blend > swap.half).all()
  and f"{one.max():.1f}" == macro("Digital")
  and (swap["size"] < swap.half).all(),
  [one.max(), swap[["half", "size", "blend"]].round(3).to_dict("list")],
)
call, local = (thin.xs(p, level="product") for p in ("forward", "local"))
far_ = local[local.index.get_level_values("z") != 0]
share = [*(call["size"] / call.half), *(call["shape"] / call["size"])]
check(
  "supplement",
  "changes by about half the spread of an option at the money, mostly because "
  "of the level. The local volatility changes by more than that, and away from "
  "the money the coordinate alone changes it about as much.",
  abs(share[0] - 1) < 0.2
  and share[1] < 0.5
  and (local["size"] > local.half).all()
  and (far_["shape"] / far_["size"]).between(0.7, 1.5).all(),
  [share, (far_["shape"] / far_["size"]).round(2).tolist()],
)
share = full.xs("forward", level="product")
share = (share["size"] / share.half).tolist()
check(
  "article",
  "Where all expiries are listed, the choice hardly changes a price.",
  full.xs("digital", level="product")["size"].max() < 0.05
  and full.xs("variance", level="product")["size"].max() < 0.01
  and max(share) < 0.4,
  share,
)
print("wrong:", bad)
sys.exit(bad > 0)
