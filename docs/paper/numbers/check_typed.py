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
from experiments.benchmark.rules_report import SHORT, finer, skew_errors
from experiments.benchmark.rules_run import MAIN, SECOND
from experiments.paper_figure import PARTS, SPARSE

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
  ("$k/V$, $V$", "\\gamma(\\gamma-1)", g * (g - 1)),
  ("$k/V$, $V^2$", "\\gamma^2-1", g * g - 1),
  ("local volatility constant in time", "\\gamma^2-4", g * g - 4),
  (
    "call prices",
    "(\\gamma-1)(\\gamma-2)",
    (g - 1) * (g - 2),
  ),
  (
    "$k$, $V^2$",
    "\\gamma(\\gamma-2)",
    g * (g - 2),
  ),
  (
    "$d_1$ or $d_2$, $V$",
    "\\gamma(\\gamma-1)",
    g * (g - 1),
  ),
  ("$k/\\sqrt T$, $\\log V$", "(\\gamma-1)^2", (g - 1) ** 2),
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
v = v[v.design.isin(WIDER)]
check(
  "supplement",
  "With every choice and the observed volatility at the money the rays are "
  "closer to the quotes, and no interval contains zero.",
  v.own_hi95.max() < 0,
  v.own_hi95.max(),
)
check(
  "supplement",
  "With the interpolated one the changes are smaller, and some intervals "
  "contain zero.",
  (v.linear > v.own).all() and 0 < (v.linear_hi95 > 0).sum() < len(v),
  [v.linear.min(), v.linear.max(), int((v.linear_hi95 > 0).sum()), len(v)],
)
v = pd.read_csv(report / "region_far.csv")
v = v.set_index(["design", "data", "region"]).sort_index()
monthly = v.loc["monthlies"]
v = v.loc[[*WIDER]]
check(
  "supplement",
  "With the observed volatility at the money the rays are closer than equal "
  "strike in every class on the sparse chains, and in all nine classes of the "
  "monthly chains",
  v.own.max() < 0 and monthly.own.max() < 0 and len(monthly) == 9,
  [v.own.max(), monthly.own.max()],
)
w = v.linear.abs().unstack("region")
check(
  "supplement",
  "so there the two rules differ least",
  (w.idxmin(axis=1) == "core").all(),
  w.round(2).to_dict("index"),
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
v = pd.read_csv(report / "lines.csv")
v = v[v.data.eq("spx") & v.maturity.eq("beyond 14d")].iloc[0]
check(
  "article",
  "The first is closer on all days but one on the S\\&P~500",
  round(v.days * (1 - v.closer)) == 1,
  [v.days, v.closer],
)

# the lines of the figure of the skew, from the smiles of the run
lines = {}
for ds in PAPER:
  part = [("fit", "==", MAIN), ("rule", "==", "rays"), ("design", "==", SPARSE)]
  x = pd.read_parquet(root / f"rules-{ds}" / "errors.parquet", filters=part)
  x = x[365 * x["T"] > SHORT].drop_duplicates(["snapshot", "e"])
  x = skew_errors(x, pd.read_parquet(root / f"rules-{ds}" / "smiles.parquet"))
  day = x.groupby([np.digitize(x["at"], PARTS), "snapshot"])
  lines[ds] = day[["rays_own", "strike_own"]].mean().groupby(level=0).mean()
strike, rays = (
  pd.DataFrame({ds: x[f"{r}_own"] for ds, x in lines.items()})
  for r in ("strike", "rays")
)
half = len(PARTS) // 2  # the class that ends halfway
least = strike.loc[half : half + 1].mean()
check(
  "article",
  "most of all halfway between two expiries, where the mean error is about "
  "$9\\%$ to $12\\%$, depending on the index",
  strike.idxmin().isin([half, half + 1]).all()
  and [round(-least.max()), round(-least.min())] == [9, 12],
  strike.round(1).to_dict("list"),
)
most = rays.abs().max()
check(
  "article",
  "the mean error stays within $3\\%$ everywhere on the S\\&P~500 and the "
  "Nasdaq-100, and within about $5\\%$ on the Russell~2000",
  most[["spx", "ndx"]].max() < 3 and round(most["rut"]) == 5,
  rays.round(1).to_dict("list"),
)
# the announcements of the single stocks
x = pd.read_parquet(
  root / "stocks" / "errors.parquet",
  columns=["symbol", "announcement"],
  filters=[("fit", "==", MAIN), ("rule", "==", "rays")],
).drop_duplicates()
names = (
  "TSLA, AMD, AMZN, NFLX, ADBE, PANW, BRK.B, ABNB, BA, NOW, FSLR, ON, PDD, "
  "ANET, MELI, ULTA, CMG, ENPH, CRWD and LULU"
)
check(
  "supplement",
  "Of these we kept the 20 with the largest traded value in May 2023: "
  f"{names}.",
  {*x.symbol} == {*re.split(", | and ", names)}
  and x.symbol.nunique() == 20
  and str(len(x)) == macro("StockAnn"),
  [len(x), sorted({*x.symbol})],
)
v = pd.read_csv(root / "stocks" / "regions.csv")
v = v[v.window.eq("before") & v.design.eq("across")]
v = v.set_index(["fit", "region"]).sort_index()
check(
  "supplement",
  "the rays are closer between one and $2.5$ standard deviations from the "
  "money. Within one the intervals contain zero. Beyond $2.5$ they contain "
  "zero for the calls, and for the options out of the money equal strike is "
  "closer. All this holds with raw SVI, too.",
  all(
    x.hi95 < 0
    if region == "shoulder"
    else x.lo95 > 0
    if region == "wing" and fit.endswith("-otm")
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
  "The largest one of White's rule, over all chains of the indexes and both "
  "fits, makes the implied volatility at the later date \\nFallsMost{} basis "
  "points too low. On only \\nFallsAbove{} pairs of expiries is this more than "
  "half the bid--ask spread at the same place",
  f"{v:.0f}" == macro("FallsMost")
  and len(falls[falls.fall > falls.half].drop_duplicates(PAIR))
  == int(macro("FallsAbove")),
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
v = x[x.design.eq("all")]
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
# the pairs on which the quotes force a fall. That both have a gap around the
# money was seen in the quotes, on 24 March 2026 and on 6 February 2025.
v = pd.concat(log[ds] for ds in PAPER)
v = v[(v.growth < -1e-9) & (v.forced > 0)]
v = {
  fit: {(*x,) for x in t[["underlying", "day"]].values}
  for fit, t in v.groupby("fit")
}
check(
  "supplement",
  "This happens for one pair with CVI, and for this pair and another one with "
  "raw SVI.",
  v
  == {
    MAIN: {("RUT", "20260324")},
    SECOND: {("RUT", "20260324"), ("SPX", "20250206")},
  },
  v,
)
# the days with the fewest expiries, and the median number
few = {}
for ds in ("spx", "ndx"):
  x = pd.read_parquet(
    root / f"rules-{ds}/smiles.parquet",
    columns=["fit", "design", "day", "T"],
    filters=[("fit", "==", MAIN), ("design", "==", "all")],
  )
  x = x.groupby("day")["T"].nunique().sort_values()
  few[ds] = (int(x.median()), [*x.head(3).items()])
check(
  "supplement",
  "such as 8 on the S\\&P~500 on December 2, 2024, where the median is 55, and "
  "12 and 16 on the Nasdaq-100 on February 4, 2025, and July 30, 2024, where "
  "it is 45.",
  few["spx"][0] == 55
  and few["ndx"][0] == 45
  and few["spx"][1][0] == ("20241202", 8)
  and few["ndx"][1][:2] == [("20250204", 12), ("20240730", 16)],
  few,
)
# products, in points of volatility or of probability, on both chains
v = pd.read_csv(report / "money.csv").set_index("data").loc["spx"]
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
share = (call["size"] / call.half).tolist()
check(
  "supplement",
  "At two standard deviations the local volatility changes by more than twice "
  "the spread of an option at the money. At the money both rules have the same "
  "volatility at every date. There the local volatility, and that of the call "
  "that starts at the hidden expiry, change by less than half that spread.",
  max(share) < 1
  and (far_["size"] > 4 * far_.half).all()
  and (local["size"] < local.half).drop(far_.index).all(),
  [share, local[["half", "size"]].round(2).to_dict("index")],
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
