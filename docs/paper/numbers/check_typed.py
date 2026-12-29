"""Compare numbers typed in the article and the supplement with their sources.

  make paper-numbers RESULTS=DIR CBOE=DIR
  python -B docs/paper/numbers/check_typed.py RESULTS CBOE

Run it whenever the results change, after make_numbers.py (the first command
does both), and when a sentence with a typed number changes. No other program
sees these numbers: a new run changes the macros and the tables, and leaves what
is typed as it was. It needs the results, so CI cannot run it.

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

# reach of the condition on single stocks
q = pd.read_csv(root / "stocks" / "reach.csv")
first = q[q.fit == "lscw"]
check(
  "article",
  "On single stocks it is at most $2.5$ with the first",
  round(first.reach.max(), 1) == 2.5,
  first.reach.tolist(),
)
second = q[q.fit == "cvi"].iloc[0]
check(
  "supplement",
  "at most $3.9$ between the end knots of the smiles and $20.3$ in all",
  (round(second.near, 1), round(second.reach, 1)) == (3.9, 20.3),
  [second.near, second.reach],
)
check(
  "supplement",
  "over $9{,}966$ pairs",
  second.pairs == 9966,
  int(second.pairs),
)
f = pd.read_parquet(root / "stocks" / "fits.parquet")
f = f[f.fit == "cvi"].ok
for name in FILES:
  check(
    name,
    "in 17 of 4,720 cases",
    ((~f).sum(), len(f)) == (17, 4720),
    [int((~f).sum()), len(f)],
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
  "over both rules on the Russell~2000 in 2024, and at the factor $2.2$ also "
  "over equal strike for bitcoin in 2023 and for ether in 2022 and 2023",
  none
  == {
    *(
      (over, "rut", d, "2024")
      for over in ("usual", "strike")
      for d in ("thin-0.4", "thin-0.8")
    ),
    ("strike", "btc-2022-24", "thin-0.4", "2023"),
    ("strike", "eth-2022-24", "thin-0.4", "2022"),
    ("strike", "eth-2022-24", "thin-0.4", "2023"),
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
check(
  "supplement",
  "there the rays have the smaller error",
  all(
    m.loc[("rut", d, "14-60d")].rays < m.loc[("rut", d, "14-60d")].strike
    for d in ("thin-0.4", "thin-0.8")
  ),
  "rut, 14-60d",
)

# claims, and what the evaluation leaves out
v = pd.read_csv(report / "fourth_cvi.csv")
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
  "was $0.0052$ above that of the usual rule",
  round(v[v.index.isna()].item(), 4) == 0.0052,
  v.tolist(),
)
check(
  "supplement",
  "From July 2025 on the difference was $0.0009$",
  round(v[v.index.notna()].item(), 4) == 0.0009,
  v.tolist(),
)
v = pd.read_csv(root / "stocks" / "levels.csv")
v = v[v.level.eq("power") & v.window.eq("before") & v.design.ne("monthly")]
v = v[v.design.ne("across")].groupby("fit").change
v = pd.DataFrame({"lo": v.min(), "hi": v.max()}).mul(100).round()
check(
  "supplement",
  "their errors are 1\\% to 2\\% above those at equal strike on calls and 4\\% "
  "to 5\\% above them on the options out of the money",
  v.loc["lscw"].tolist() == [1, 2] and v.loc["lscw-otm"].tolist() == [4, 5],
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
v = pd.read_csv(root / "stocks" / "rules.csv")
v = v[v.fit.eq("lscw") & v.window.eq("before") & v.design.eq("monthly")]
v = v.set_index("against").change[["quantiles", "normal"]]
check(
  "supplement",
  "the last two are 2\\% farther instead",
  all(round(100 * x) == -2 for x in v),
  v.tolist(),
)

# expiries and closes without a price
x = pd.read_parquet(
  root / "stocks" / "errors.parquet",
  columns=["symbol", "day", "window", "design", "fit", "rule", "own"],
  filters=[
    ("rule", "in", ["normal", "bass"]),
    ("fit", "in", ["lscw", "cvi"]),
    ("design", "in", ["next", "ends", "across"]),
  ],
)
x = x[x.own.isna()].drop(columns="own").drop_duplicates()
v = x.groupby("rule").size()
check(
  "supplement",
  "normal volatility gave no price at 38 closes and the Bass model at 41",
  (v["normal"], v["bass"]) == (38, 41),
  v.to_dict(),
)
BETWEEN = ["cycle-1", "cycle-2", "cycle-3"]
BETWEEN += ["monthlies", "thin-0.4", "thin-0.8"]
lost = {}
total = 0
for data in (
  "spx-2023-24",
  "spx-2026",
  "ndx",
  "rut",
  "btc-2022-24",
  "eth-2022-24",
):
  x = pd.read_parquet(
    root / f"rules-{data}" / "errors.parquet",
    columns=["snapshot", "clock", "design", "e", "T", "power"],
    filters=[
      ("fit", "==", "lscw"),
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
  "at 33 of the 147,057 hidden expiries",
  (sum(lost.values()), total) == (33, 147057),
  [lost, total],
)
check(
  "supplement",
  "3 of SPX in 2023 and 2024, 9 of the Nasdaq-100, 12 of bitcoin "
  "and 9 of ether",
  list(lost.values()) == [3, 0, 9, 0, 12, 9],
  lost,
)
# SPX in 2026: the quotes of Figure 1, and the skews of Figure 3. The medians
# that the text takes from the two figures need the quotes: `make paper-figures`
# prints them.
run = root / "rules-spx-2026"
x = pd.read_parquet(
  run / "errors.parquet",
  columns=[
    *("snapshot", "design", "rule", "T", "T0", "T1"),
    *("n", "in_err", "in_power"),
  ],
  filters=[
    ("fit", "==", "lscw"),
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
  "inside the spread for $77\\%$ of the hidden quotes, and the usual rule for "
  "$62\\%$",
  [round(v) for v in share] == [77, 62],
  share,
)
check(
  "article",
  "on the 242 days of our sample of 2026",
  x.snapshot.nunique() == 242,
  x.snapshot.nunique(),
)
s = pd.read_parquet(run / "smiles.parquet")
s = s[s.fit.eq("lscw") & s.clock.eq("trading") & s.design.eq("all")]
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
  "the mean size of the error is $2.5\\%$ along rays and $9.0\\%$ at equal "
  "strike. With \\eqref{eq:level-rule} it is $2.5\\%$ and $8.9\\%$, and with a "
  "linear variance $2.8\\%$ and $8.6\\%$",
  [round(v, 1) for v in size.values()] == [2.5, 9.0, 2.5, 8.9, 2.8, 8.6],
  list(size.values()),
)
print("wrong:", bad)
sys.exit(bad > 0)
