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


def pct(x):
  return f"{100 * x:+.0f}"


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
  "allows an implied volatility of up to $490\\%$ at one year, and "
  "\\eqref{eq:variance} always holds",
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
  "The right side is $0.62$ for $s=1\\%$, $0.78$ for $2\\%$ "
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
check(
  "article",
  "the factors are $0.24$ for $V$ along rays, $0.44$ for $V^2$ along rays, and "
  "$-0.96$ at equal strike",
  [round(x, 2) for x in (g * (g - 1), g * g - 1, g * (g - 2))]
  == [0.24, 0.44, -0.96],
  [g * (g - 1), g * g - 1, g * (g - 2)],
)
check(
  "article",
  "for $\\gamma$ between $0.5$ and about $1.37$ it is smaller than at equal "
  "strike",
  round((1 + math.sqrt(3)) / 2, 2) == 1.37,
  (1 + math.sqrt(3)) / 2,
)
check(
  "article",
  "it is $-2.6$ (equal strike: $-0.96$)",
  round(g * g - 4, 1) == -2.6,
  g * g - 4,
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

# chains of single stocks without a fit
f = pd.read_parquet(root / "stocks" / "fits.parquet")
f = f[f.fit.isin([MAIN, SECOND])]
check(
  "supplement",
  "We left out 4 of the 4,720 chains, on two closes, with either fit",
  f.groupby("fit").size().eq(4720).all()
  and f[~f.ok].groupby("fit").size().tolist() == [4, 4]
  and len(f[~f.ok].drop_duplicates(["symbol", "day"])) == 2,
  f[~f.ok].groupby("fit").size().to_dict(),
)

# single years
b = pd.read_csv(report / "robust.csv").set_index(["data", "design", "case"])


def year(data, design, case):
  x = b.loc[(data, design, case)]
  return [pct(x.change), pct(x.change_lo95), pct(x.change_hi95)]


def fmt(v):
  return f"${v[0]}\\%$ [${v[1]}$, ${v[2]}$]"


for data, design, case, tail in [
  ("rut", "monthlies", "2023", " on the Russell~2000 in 2023"),
  ("ndx", "monthlies", "2023", " on the Nasdaq-100 in 2023"),
  ("spx-2023-24", "monthlies", "2023", " on SPX in 2023"),
  ("rut", "one-out", "2023", " in 2023"),
  ("rut", "one-out", "2024", " in 2024"),
  ("rut", "cycle", "2023", " in 2023"),
]:
  v = year(data, design, case)
  check("supplement", fmt(v) + tail, True, v)
y = b.reset_index()
y = y[y.case.str.fullmatch(r"20\d\d")]
lost = {(r.data, r.design, r.case) for r in y.itertuples() if r.change > 0}
check(
  "supplement",
  "there are losses against the usual rule in single years",
  len(lost) == 6
  and all(d in ("monthlies", "one-out", "cycle") for _, d, _ in lost),
  sorted(lost),
)
check(
  "supplement",
  "no choice and no year turns a gain into a loss",
  (lambda z: z.change.max() < 0 and z.same.max() < 0)(
    b.reset_index()[
      lambda z: (
        z.design.isin(["thin-0.4", "thin-0.8"])
        & ~z.data.isin(["spx-dev", "crypto-dev"])
      )
    ]
  ),
  "largest change and same below zero",
)

z = y[y.design.isin(["thin-0.4", "thin-0.8"])]
z = z[z.data.isin(["spx-2023-24", "ndx", "rut", "btc-2022-24", "eth-2022-24"])]
none = {
  (over, r.data, r.design, r.case)
  for over, hi in (("usual", "change_hi95"), ("strike", "same_hi95"))
  for r in z[z[hi] > 0].itertuples()
}
check(
  "supplement",
  "over both rules on the Russell~2000 in 2024 and, at the factor $2.2$, for "
  "ether in 2022, and at this factor also over equal strike for bitcoin in "
  "2023",
  none
  == {
    *(
      (over, "rut", d, "2024")
      for over in ("usual", "strike")
      for d in ("thin-0.4", "thin-0.8")
    ),
    ("strike", "btc-2022-24", "thin-0.4", "2023"),
    ("strike", "eth-2022-24", "thin-0.4", "2022"),
    ("usual", "eth-2022-24", "thin-0.4", "2022"),
  },
  sorted(none),
)

# exponents and the two failures of the prediction
x = pd.read_csv(report / "exponents.csv").set_index(["data", "maturity"])
v = x.loc[("spx-test", "0-14d")]
check(
  "supplement",
  f"the exponent is ${v.g:.2f}$ [${v.lo95:.2f}$, ${v.hi95:.2f}$]",
  True,
  v[["g", "lo95", "hi95"]].tolist(),
)
v = x.loc[("rut", "14-60d")]
check("supplement", f"it is ${v.g:.2f}$ between 14 and 60 days", True, v.g)
m = pd.read_csv(report / "power_maturity.csv").set_index(
  ["data", "design", "maturity"]
)
p, q = (
  m.loc[("spx-test", "thin-0.4", "0-14d")],
  m.loc[("spx-test", "thin-0.8", "0-14d")],
)
check(
  "supplement",
  f"${p.rays:.3f}$ against ${p.strike:.3f}$ at the factor $2.2$ and "
  f"${q.rays:.3f}$ against ${q.strike:.3f}$ at the factor $5$",
  p.rays > p.strike and q.rays > q.strike,
  [p.rays, p.strike, q.rays, q.strike],
)
WIDER = ("thin-0.4", "thin-0.8")
SIX = ("spx-2023-24", "spx-2026", "ndx", "rut", "btc-2022-24", "eth-2022-24")
off = {}  # the changes from equal strike to rays that the exponent gets wrong
for (data, maturity), g in x.g.items():
  if data in ("spx-2023-24", "spx-dev", "spx-test", "ndx", "rut"):
    c = [m.loc[(data, d, maturity)] for d in WIDER]
    c = [r.rays / r.strike - 1 for r in c]
    c = [v for v in c if (v < 0) != (g < 1.5)]
    if c:
      off[data, maturity] = c
check(
  "article",
  "in five of their 20 classes of maturity the rule that $\\gamma$ favors, "
  "rays or equal strike, is the farther one on at least one sparse chain",
  len(off) == 5,
  off,
)
one = [("ndx", "0-14d"), ("rut", "0-14d"), ("spx-2023-24", "14-60d")]
g = [f"${x.g[at]:.2f}$" for at in one]
check(
  "supplement",
  "wrong on one of the two chains, by at most 4\\% of the error. They are the "
  f"Nasdaq-100 ({g[0]}) and the Russell~2000 ({g[1]}) within two weeks, and "
  f"SPX in 2023 and 2024 between 14 and 60 days ({g[2]})",
  {at for at, c in off.items() if len(c) == 1} == {*one}
  and round(100 * max(abs(off[at][0]) for at in one)) == 4,
  off,
)
check(
  "supplement",
  "but there the rays have the smaller error on both chains",
  len(off["rut", "14-60d"]) == 2 and max(off["rut", "14-60d"]) < 0,
  off["rut", "14-60d"],
)
v = [
  m.loc[(data, d, "0-14d")].rays / m.loc[(f"{data}:calendar", d, "0-14d")].rays
  for data in ("btc-2022-24", "eth-2022-24")
  for d in ("one-out", *WIDER)
]
full, v = (
  [100 * v[i] - 100 for i in (0, 3)],
  [100 - 100 * v[i] for i in (1, 2, 4, 5)],
)
check(
  "supplement",
  "by $-1\\%$ for bitcoin and $+3\\%$ for ether",
  [round(a) for a in full] == [-1, 3],
  full,
)
check(
  "supplement",
  "the errors along rays by 24\\% to 36\\%",
  (round(min(v)), round(max(v))) == (24, 36),
  v,
)


# claims, and what the evaluation leaves out
def failed(fit):
  """The tests of the claims, one set for each round, and those that fail."""
  end = "" if fit == MAIN else f"_{fit}"
  rows = []
  for file, sets in {
    "claims": ("spx-2023-24", "eth-test:calendar"),
    "second": ("spx-2026", "btc-test:calendar"),
    "third": ("btc-2022-24", "eth-2022-24"),
    "fourth": ("ndx", "rut"),
  }.items():
    t = pd.read_csv(report / f"{file}{end}.csv")
    t = t[t.data.isin(sets)]
    rows.append(t if "since" not in t else t[t.since.isna()])
  t = pd.concat(rows)
  own = pd.read_csv(root / "stocks" / "claims.csv")
  own = own[own.fit.eq(fit)]
  bad = t[~t.passed.astype(bool)]
  bad = [f"{a} {b} {c}" for a, b, c in zip(bad.claim, bad.data, bad.on)]
  return len(t) + len(own), bad + own[~own.passed].design.tolist()


v = {fit: failed(fit) for fit in (MAIN, SECOND)}
n, bad_main = v[MAIN]
check(
  "supplement",
  "There are five, in 9 of the 54 tests",
  n == 54 and len(bad_main) == 9 and len({x.split()[0] for x in bad_main}) == 5,
  v[MAIN],
)
check("article", "Five claims failed, in 9 of the other 47 tests", True, n)
more = sorted({*v[SECOND][1]} - {*bad_main})
check(
  "supplement",
  "With raw SVI the gains are smaller, and 13 of the 54 tests fail. These are "
  "the same nine and four more",
  v[SECOND][0] == 54
  and len(v[SECOND][1]) == 13
  and {*bad_main} < {*v[SECOND][1]}
  and [x.split()[0] for x in more] == ["4b", "d", "next"],
  more,
)
v = pd.read_csv(report / "fourth.csv")
v = v[v.data.eq("rut") & v.claim.eq("4b") & v.since.isna()]
v = 100 * v[v.on.str.contains("thin-0.4.*new level")].change.item()
check(
  "supplement",
  "where the rule is 10.3\\% better than equal strike",
  round(v, 1) == -10.3,
  v,
)
v = pd.read_csv(report / "fourth.csv")
v = v[v.data.eq("rut") & v.claim.eq("4c")].set_index("since")["diff"]
check(
  "supplement",
  "was $0.0051$ above that of the usual rule",
  round(v[v.index.isna()].item(), 4) == 0.0051,
  v.tolist(),
)
check(
  "supplement",
  "From July 2025 on the difference was $0.0006$",
  round(v[v.index.notna()].item(), 4) == 0.0006,
  v.tolist(),
)
v = pd.read_csv(root / "stocks" / "levels.csv")
v = v[v.level.eq("power") & v.window.eq("before") & v.design.ne("monthly")]
v = v[v.design.ne("across")].groupby("fit").change
v = pd.DataFrame({"lo": v.min(), "hi": v.max()}).mul(100).round()
check(
  "supplement",
  "their errors are 2\\% to 3\\% above those at equal strike on calls and 5\\% "
  "to 6\\% above them on the options out of the money",
  v.loc[MAIN].tolist() == [2, 3] and v.loc[f"{MAIN}-otm"].tolist() == [5, 6],
  v.T.to_dict("list"),
)
v = pd.read_csv(report / "power_far.csv").set_index(["data", "design"])
v = v.loc[[("rut", "cycle"), ("rut", "monthlies")]]
v = 100 * (1 - v["quantiles"] / v.rays)
check(
  "supplement",
  "by 1\\% to 2\\% on the cycle and the monthly chain of the Russell~2000",
  (round(v.min()), round(v.max())) == (1, 2),
  v.tolist(),
)
v = pd.read_csv(report / "power_far.csv").set_index(["data", "design"])
v = v[v.index.isin([(d, c) for d in SIX for c in WIDER])]
v = v[["white", "shape"]].div(v.rays, axis=0) - 1
check(
  "supplement",
  "Only on the Nasdaq-100 at the factor $2.2$ are they slightly above",
  len(v) == 12
  and (v.loc[("ndx", "thin-0.4")].between(0, 0.02)).all()
  and (v.drop(("ndx", "thin-0.4")) < 0).all(axis=None),
  v.max(axis=1).round(3).tolist(),
)
v = pd.read_csv(report / "fourth.csv")
v = v[v.claim.eq("4e") & v.on.str.contains("thin-0.4") & v.since.notna()]
v = v.set_index("data").change
check(
  "supplement",
  "From July 2025 on they are closer by 7\\% and 11\\%",
  (round(-100 * v["ndx"]), round(-100 * v["rut"])) == (7, 11),
  v.to_dict(),
)
# the error of another rule over that of rays, minus one, on the closes that
# both price
v = pd.read_csv(root / "stocks" / "rules.csv")
v = v.set_index(["fit", "window", "design", "against"])
c = 100 * (v.base / v.rays - 1)
THREE = ["rays-variance", "quantiles", "normal"]


def over(fit, window, designs, rules):
  return [c[fit, window, d, r] for d in designs for r in rules]


v = over(MAIN, "before", ["next", "ends"], THREE)
check(
  "supplement",
  "errors 2\\% to 10\\% below those of $V$ along rays on the days that both",
  (round(max(v)), round(min(v))) == (-2, -10),
  v,
)
v = over(MAIN, "before", ["monthly"], THREE[1:])
check(
  "supplement",
  "the last two are 2\\% farther instead",
  all(round(x) == 2 for x in v),
  v,
)
v = [
  over(f"{MAIN}-otm", "before", d, r)
  for d in (["next", "ends"], ["monthly"])
  for r in (THREE[:1], THREE[1:])
]
check(
  "supplement",
  "With the options out of the money only the first of the three is still "
  "better, but not if the monthly expiries are kept",
  max(v[0]) < 0 and min(v[1] + v[2] + v[3]) > 0,
  v,
)
v = over(MAIN, "ordinary", ["ends"], THREE[1:])
check(
  "supplement",
  "two are 35\\% to 41\\% above those along rays",
  (round(min(v)), round(max(v))) == (35, 41),
  v,
)
v = [
  (100 + c[fit, "before", "across", "strike-event"])
  / (100 + c[fit, "before", "across", "strike"])
  for fit in (MAIN, f"{MAIN}-otm")
]
check(
  "supplement",
  "has $1.4$ to $2$ times the error of equal strike",
  [round(x, 1) for x in v] == [2, 1.4],
  v,
)
v = pd.read_csv(root / "stocks" / "regions.csv")
v = v[v.window.eq("before") & v.design.eq("across")]
v = v.set_index(["fit", "region"]).sort_index()
check(
  "supplement",
  "Beyond, the intervals contain zero. With the second fit they contain zero "
  "in all three regions",
  all(
    x.lo95 < 0 < x.hi95
    for (fit, region), x in v.iterrows()
    if region == "wing" or fit.startswith(SECOND)
  ),
  v.change.round(3).to_dict(),
)

# expiries and closes without a price
x = pd.read_parquet(
  root / "stocks" / "errors.parquet",
  columns=["symbol", "day", "window", "design", "fit", "rule", "own"],
  filters=[
    ("rule", "in", ["normal", "bass"]),
    ("fit", "in", [MAIN, SECOND]),
    ("design", "in", ["next", "ends", "across"]),
  ],
)
x = x[x.own.isna()].drop(columns="own").drop_duplicates()
v = x.groupby("rule").size()
check(
  "supplement",
  "normal volatility gave no price at 70 closes and the Bass model at 302",
  (v["normal"], v["bass"]) == (70, 302),
  v.to_dict(),
)
BETWEEN = ["cycle-1", "cycle-2", "cycle-3"]
BETWEEN += ["monthlies", "thin-0.4", "thin-0.8"]
lost = {}
total = 0
for data in SIX:
  x = pd.read_parquet(
    root / f"rules-{data}" / "errors.parquet",
    columns=["snapshot", "clock", "design", "e", "T", "power"],
    filters=[
      ("fit", "==", MAIN),
      ("rule", "==", "bass"),
      (
        "design",
        "in",
        BETWEEN,
      ),
    ],
  )
  main = "trading" if x.clock.eq("trading").any() else "calendar"
  x = x[x.clock.eq(main) & (365 * x["T"] > 14)]
  x = x.groupby(["design", "snapshot", "e"], observed=True).power
  x = x.agg(lambda t: t.isna().any())
  lost[data] = int(x.sum())
  total += len(x)
check(
  "supplement",
  "at 1,266 of the 147,057 hidden expiries",
  (sum(lost.values()), total) == (1266, 147057),
  [lost, total],
)
check(
  "supplement",
  "732 of SPX in 2026, 192 of SPX in 2023 and 2024, 329 of the Nasdaq-100, 6 "
  "of the Russell~2000 and 7 of bitcoin and ether",
  list(lost.values()) == [192, 732, 329, 6, 3, 4],
  lost,
)
# the claims on arbitrage at every strike, and points without local volatility
CLAIMED = {"spx-2023-24": None, "eth-test": "calendar", "spx-2026": None}
CLAIMED |= {"btc-test": "calendar", "btc-2022-24": None, "eth-2022-24": None}
CLAIMED |= {"ndx": None, "rut": None}
pairs, fails, arbitrage = {}, {}, 0
for data, clock in CLAIMED.items():
  g = pd.read_parquet(
    root / f"rules-{data}" / "gaps.parquet",
    columns=["fit", "clock", "ok", "g_rays"],
  )
  g = g[g.clock.eq(clock)] if clock else g
  for fit, h in g.groupby("fit"):
    pairs[fit, data], fails[fit, data] = len(h), int((~h.ok).sum())
  arbitrage += int((g.g_rays < -1e-9).sum())
found = {data: n for (fit, data), n in fails.items() if fit == MAIN and n}
check(
  "supplement",
  "for 9 of the 38,881 pairs of SPX in 2026 and for 52 of the 117,706 pairs "
  "of the Nasdaq-100",
  found == {"spx-2026": 9, "ndx": 52}
  and [pairs[MAIN, d] for d in found] == [38881, 117706],
  found,
)
n = [sum(v for (f, _), v in t.items() if f == SECOND) for t in (fails, pairs)]
check(
  "supplement",
  "With raw SVI it fails for 3,917 of the 382,881 pairs of the four sets.",
  n == [3917, 382881],
  n,
)
check(
  "supplement",
  "In every form the averages along rays have no arbitrage",
  not arbitrage,
  arbitrage,
)
none = pd.DataFrame(0, index=[MAIN, SECOND], columns=["n", "all", "usual", "V"])
at = ["snapshot", "fit", "design", "e", "z"]
for data in SIX:
  v = pd.read_parquet(
    root / f"rules-local-{data}.parquet",
    columns=[*at, "rule", "full", "err", "power"],
    filters=[("rule", "in", ["rays", "strike"])],
  )
  one, zero = v.drop_duplicates(at), lambda x: x.abs() < 1e-9
  for name, x, bad_ in (
    ("n", one, one.full.notna()),
    ("all", one, zero(one.full)),
    ("usual", v, v.rule.eq("strike") & zero(v.full + v.err)),
    ("V", v, v.rule.eq("rays") & zero(v.full + v.power)),
  ):
    none[name] += bad_.groupby(x.fit).sum()
check(
  "supplement",
  "at 12 of the 572,875 points of the six samples with the first fit and at "
  "2,120 with the second. On the sparse chains it is so at 5 points or fewer "
  "with the usual rule and averages of $V$ along rays with the first fit, and "
  "at 165 with the second.",
  none.n.eq(572875).all()
  and none["all"].tolist() == [12, 2120]
  and none.loc[MAIN, ["usual", "V"]].max() <= 5
  and none.loc[SECOND, ["usual", "V"]].eq(165).all(),
  none.to_dict("index"),
)
# SPX in 2026: the quotes of Figure 1, and the skews of Figure 3. The means
# that the text takes from the two figures need the quotes: `make
# paper-figures` prints them.
run = root / "rules-spx-2026"
x = pd.read_parquet(
  run / "errors.parquet",
  columns=[
    *("snapshot", "design", "rule", "T", "T0", "T1"),
    *("n", "in_err", "in_power"),
  ],
  filters=[
    ("fit", "==", MAIN),
    ("clock", "==", "trading"),
    ("rule", "in", ["rays", "strike"]),
    ("design", "in", [*BETWEEN[:3], "thin-0.8"]),
  ],
)
x = x[365 * x["T"] > 14.01]
share = x[x.design.isin(BETWEEN[:3])].groupby("rule")
share = share[["in_power", "in_err"]].sum().div(share.n.sum(), axis=0)
share = [100 * share.in_power["rays"], 100 * share.in_err["strike"]]
check(
  "article",
  "inside the spread for $76\\%$ of the hidden quotes, and the usual rule for "
  "$62\\%$",
  [round(v) for v in share] == [76, 62],
  share,
)
check(
  "article",
  "over the 242 days of our sample of 2026",
  x.snapshot.nunique() == 242,
  x.snapshot.nunique(),
)
s = pd.read_parquet(run / "smiles.parquet")
s = s[s.fit.eq(MAIN) & s.clock.eq("trading") & s.design.eq("all")]
s = s.set_index(["snapshot", "T"])[["atm", "slope", "tau"]]
x = x[x.design.eq("thin-0.8")].drop_duplicates(["snapshot", "T"])
(a, m, t), (a0, m0, t0), (a1, m1, t1) = (
  s.reindex(pd.MultiIndex.from_frame(x[["snapshot", c]])).to_numpy().T
  for c in ("T", "T0", "T1")
)
u = (t - t0) / (t1 - t0)
power = a0 * (a1 / a0) ** (np.log(t / t0) / np.log(t1 / t0))
levels = a, power, np.sqrt((1 - u) * a0**2 + u * a1**2)
fine = (a0 < a) & (a < a1) & (m < 0)
size = {}
for i, v in enumerate(levels):
  for p in (1, 2):  # b = V(0) V'(0) is linear in V(0)^p (Proposition 4.1)
    w = (v**p - a0**p) / (a1**p - a0**p)
    e = ((1 - w) * a0 * m0 + w * a1 * m1) / v / m - 1
    size[i, p] = 100 * np.abs(e[fine]).mean()
check(
  "article",
  "the mean size of the error is $2.6\\%$ along rays and $9.1\\%$ at equal "
  "strike. With \\eqref{eq:level-rule} it is $2.6\\%$ and $9.0\\%$, and with a "
  "linear variance $2.9\\%$ and $8.7\\%$",
  [round(v, 1) for v in size.values()] == [2.6, 9.1, 2.6, 9.0, 2.9, 8.7],
  list(size.values()),
)
print("wrong:", bad)
sys.exit(bad > 0)
