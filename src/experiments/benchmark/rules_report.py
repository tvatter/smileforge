"""Tables and claims of the comparison of the rules between expiries.

Reads the runs results/rules-DATASET (rules_run.py) and writes one CSV per
table and RULES.md, never into the repository. docs/paper/protocol.md states
the claims, their pass rules and what each table is for; `claims` evaluates
them.

The error of a rule on one day is its mean over the held-out quotes of that
day, the coins of one date together, and a table averages it over days. A
paired difference is the mean over days of the daily differences. Intervals
are 95% percentile intervals over BOOT resamples of whole ISO weeks, each
drawn from its own numpy default_rng(SEED).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .report import fmt, iso_week
from .rules import RULES

RULE, BASE = "rays", "strike"
ORDER = [*RULES, "library"]
DESIGNS = ["one-out", "monthlies", "thin-0.4", "thin-0.8"]
BOOT, SEED = 10_000, 0
# Pass rules of the claims.
GAIN = 0.10  # (a) thinned chains, beyond SHORT: this share below BASE
TIE = 0.005  # (b) full chain: half-spreads from BASE
CLOCK = 0.5  # (d) full SPX chain: trading over calendar time
SHORT = 14.01  # days; 14 days and a rounding margin
MATURITY = (
  [0, SHORT, 60, 180, np.inf],
  ["0-14d", "14-60d", "60-180d", ">180d"],
)
# Width of a gap between kept expiries, in log sqrt(T).
WIDTH = (
  [0, 0.1, 0.2, 0.4, 0.8, np.inf],
  ["<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.8", ">0.8"],
)


def load(results, dataset):
  """The tables errors, gaps and fits of a data set's run."""
  d = Path(results) / f"rules-{dataset}"
  x, g, f = (
    pd.read_parquet(d / f"{name}.parquet")
    for name in ("errors", "gaps", "fits")
  )
  x["maturity"] = pd.cut(x["T"] * 365, *MATURITY[:1], labels=MATURITY[1])
  x["beyond"] = x["T"] * 365 > SHORT
  x["width"] = pd.cut(
    0.5 * np.log(x["T1"] / x["T0"]), WIDTH[0], labels=WIDTH[1]
  )
  return x, g, f


def main_clock(x):
  return "trading" if (x.clock == "trading").any() else "calendar"


def daily(x, value="err", by=()):
  """Mean error over quotes: rows are days (within the levels of `by`),
  columns are rules."""
  g = x.groupby([*by, "day", "rule"], observed=True)[[value, "n"]].sum()
  return (g[value] / g.n).unstack("rule").reindex(columns=ORDER)


def table(x, value="err", by=("design",)):
  """Mean over days of the daily errors, per level of `by`, with the days
  and quotes behind it."""
  by = list(by)
  out = daily(x, value, by).groupby(level=by, observed=True).mean()
  one = x[x.rule == RULE].groupby(by, observed=True)
  return out.assign(days=one.day.nunique(), quotes=one.n.sum())


def bootstrap(a, b, weeks, n=BOOT, seed=SEED):
  """The mean of a - b and the change mean(a) / mean(b) - 1 over days, with
  their 95% percentile intervals from resampled whole weeks."""
  w = np.unique(weeks, return_inverse=True)[1]
  sums = np.array([np.bincount(w, x) for x in (a, b, np.ones(len(a)))])
  m = sums.shape[1]
  draw = np.random.default_rng(seed).integers(0, m, (n, m))
  A, B, N = sums[:, draw].sum(axis=2)
  diff = np.percentile((A - B) / N, [2.5, 97.5])
  with np.errstate(divide="ignore", invalid="ignore"):  # no error at all
    change = np.percentile(A / B - 1, [2.5, 97.5])
    ratio = np.mean(a) / np.mean(b)
  return dict(
    diff=np.mean(a - b),
    lo95=diff[0],
    hi95=diff[1],
    change=ratio - 1,
    change_lo95=change[0],
    change_hi95=change[1],
  )


def compare(x, rule=RULE, base=BASE, value="err"):
  """The paired comparison of two rules on the rows x."""
  d = daily(x, value)[[rule, base]].dropna()
  a, b = d[rule].to_numpy(), d[base].to_numpy()
  weeks = iso_week([f"_{day}T" for day in d.index])
  return dict(
    {rule: a.mean(), base: b.mean()},
    **bootstrap(a, b, weeks),
    days=len(d),
    better=int((a < b).sum()),
    weeks=len(set(weeks)),
  )


def strata(x):
  """Rows of each stratum of a design: all, beyond 14 days, and the classes
  of maturity, strike and gap width."""
  yield "all", "all", x
  yield "maturity", "beyond 14d", x[x.beyond]
  for by in ("maturity", "region", "width"):
    for level, g in x.groupby(by, observed=True):
      yield by, level, g


def paired(x, others=(BASE,), value="err"):
  """RULE minus each of `others`, by design and stratum."""
  rows = []
  for design in DESIGNS:
    d = x[x.design == design]
    if not len(d):
      continue
    for by, level, g in strata(d):
      for base in others:
        c = compare(g, base=base, value=value)
        c = {("base" if k == base else k): v for k, v in c.items()}
        rows.append(
          dict(design=design, stratum=by, level=level, against=base, **c)
        )
  return pd.DataFrame(rows)


def checks(g):
  """Gaps, those where a condition of the theorem fails or its averages
  show arbitrage, and the margins (rules.conditions, rules.violations)."""

  def one(x):
    return pd.Series(
      dict(
        gaps=len(x),
        conditions_fail=int((~x.ok).sum()),
        negative_density=int((x.g < -1e-9).sum()),
        calendar_violation=int((x.order < -1e-9).sum()),
        near_max=x.near.max(),
        start_min=x.start.min(),
        far_min=x.far.min(),
        g_min=x.g.min(),
        order_min=x.order.min(),
      )
    )

  parts = {
    f"{fit}, {clock} time": one(x)
    for (fit, clock), x in g.groupby(["fit", "clock"])
  }
  return pd.DataFrame(parts).T


def clocks(x):
  """RULE on the full chain under both clocks, on the days with both."""
  x = x[(x.design == "one-out") & (x.fit == "lscw") & (x.rule == RULE)]
  x = x.assign(rule=x.clock.map({"trading": RULE, "calendar": BASE}))
  c = compare(x)
  return {
    {RULE: "trading", BASE: "calendar"}.get(k, k): v for k, v in c.items()
  }


def claims(x, g, fit="lscw"):
  """The primary claims (a) to (d) on one data set, with their outcome."""
  clock = main_clock(x)
  spx = clock == "trading"
  main = x[(x.clock == clock) & (x.fit == fit)]
  rows = []

  def add(claim, on, c, rule, ok):
    keep = ("diff", "lo95", "hi95", "change", "days", "better", "weeks")
    c = {k: c.get(k) for k in (RULE, BASE, *keep)}
    rows.append(dict(claim=claim, on=on, **c, pass_rule=rule, passed=bool(ok)))

  # Chains that trade around the clock are spaced by about 0.3 as they are.
  for design in ("thin-0.4", "thin-0.8") if spx else ("thin-0.8",):
    c = compare(main[(main.design == design) & main.beyond])
    ok = c["change"] <= -GAIN and c["hi95"] < 0
    rule = f"change <= -{GAIN:.0%} and hi95 < 0"
    add("a", f"{design}, beyond 14 days", c, rule, ok)
  c = compare(main[main.design == "one-out"])
  ok = abs(c["diff"]) <= TIE if spx else c["diff"] <= TIE
  rule = f"|diff| <= {TIE}" if spx else f"diff <= {TIE}"
  add("b", "full chain", c, rule, ok)
  t = checks(g[g.fit == fit])
  bad = t[["conditions_fail", "negative_density", "calendar_violation"]]
  n = int(t.gaps.sum())
  add(
    "c",
    f"{n} gaps, {int(bad.sum().sum())} failures",
    {},
    "none",
    not bad.any(axis=None),
  )
  if spx and fit == "lscw":
    c = clocks(x)
    ok = c["trading"] <= CLOCK * c["calendar"]
    c = {RULE: c["trading"], BASE: c["calendar"], **c}
    rule = f"trading <= {CLOCK} x calendar"
    add("d", "full chain, trading against calendar time", c, rule, ok)
  return pd.DataFrame(rows)


def coverage(x, f):
  """Days and fits behind each design: attempted, failed and why."""
  f = f.assign(tied=f.error == "two expiries at one time")
  g = f.groupby(["clock", "fit", "design"])
  out = g.agg(
    snapshots=("snapshot", "nunique"), tied=("tied", "sum"), ok=("ok", "sum")
  )
  out["failed"] = g.size() - out.tied - out.ok
  scored = x.groupby(["clock", "fit", "design"], observed=True)
  out["days"] = scored.day.nunique()
  one = x[x.rule == RULE].drop_duplicates(
    ["snapshot", "clock", "fit", "design", "e"]
  )
  cut = one.groupby(["clock", "fit", "design"]).cut
  out["expiries"], out["cut_share"] = cut.size(), cut.mean()
  return out


def main(results, datasets, dest=None):
  results = Path(results)
  dest = Path(dest) if dest else results / "rules-report"
  dest.mkdir(parents=True, exist_ok=True)
  data = {ds: load(results, ds) for ds in datasets}
  md = [
    "# Rules between expiries (`python -m experiments.benchmark "
    "rules-report`)\n",
    "Errors: distance outside the spread in half-spreads, mean over the "
    "held-out quotes of a day, then over days. Differences: "
    f"`{RULE}` minus the other rule, 95% intervals over {BOOT} resamples "
    "of whole weeks.\n",
  ]

  def put(title, tab, name, index=True):
    tab.to_csv(dest / f"{name}.csv", index=index)
    md.extend([f"## {title}\n", fmt(tab), "\n"])

  def each(make, names=("data",)):
    parts = {ds: make(ds, *data[ds]) for ds in data}
    return pd.concat(parts, names=list(names))

  def main_rows(x, fit="lscw"):
    return x[(x.clock == main_clock(x)) & (x.fit == fit)]

  tab = each(lambda ds, x, g, f: claims(x, g)).reset_index("data")
  put("Primary claims", tab.reset_index(drop=True), "claims", False)
  years = [
    claims(x[x.day.str[:4] == y], g[g.day.str[:4] == y])
    .assign(data=ds, year=y)
    .set_index(["data", "year"])
    for ds, (x, g, _) in data.items()
    if x.day.str[:4].nunique() > 1
    for y in sorted(x.day.str[:4].unique())
  ]
  if years:
    tab = pd.concat(years).reset_index()
    put("The claims year by year (secondary)", tab, "claims_year", False)
  for fit in ("lscw", "cvi"):
    tab = each(lambda ds, x, g, f, fit=fit: table(main_rows(x, fit)))
    put(f"Error at held-out expiries, {fit}", tab, f"accuracy_{fit}")
  tab = each(lambda ds, x, g, f: table(main_rows(x), by=("design", "maturity")))
  put("Error by maturity", tab, "maturity")
  tab = each(lambda ds, x, g, f: paired(main_rows(x)))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}", tab, "paired", False)
  lose = tab[tab.lo95 > 0].reset_index(drop=True)
  put(f"Where {RULE} is worse than {BASE}", lose, "losses", False)
  others = [r for r in ORDER if r not in (RULE, BASE)]
  tab = each(lambda ds, x, g, f: paired(main_rows(x), others))
  tab = tab[tab.level.isin(["all", "beyond 14d"])]
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus the other rules", tab, "paired_others", False)
  tab = each(lambda ds, x, g, f: table(main_rows(x), "own"))
  put("Error with the held-out expiry's own level (shape)", tab, "shape")
  tab = each(lambda ds, x, g, f: paired(main_rows(x), value="own"))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}, own level", tab, "paired_shape", False)
  tab = each(lambda ds, x, g, f: table(main_rows(x), by=("design", "region")))
  put("Error by region of strikes", tab, "region")
  tab = each(lambda ds, x, g, f: table(main_rows(x), by=("design", "width")))
  put("Error by width of the gap in log sqrt(T)", tab, "width")
  spx = {ds: v for ds, v in data.items() if main_clock(v[0]) == "trading"}
  if spx:
    tab = pd.DataFrame({ds: clocks(v[0]) for ds, v in spx.items()}).T
    put(f"{RULE} on the full chain, by clock", tab, "clock")
  tab = each(lambda ds, x, g, f: claims(x, g, "cvi")).reset_index("data")
  tab = tab.reset_index(drop=True)
  put("The claims with CVI as the fit (secondary)", tab, "claims_cvi", False)
  tab = each(lambda ds, x, g, f: checks(g), ("data", "fits"))
  put("Conditions of the theorem and arbitrage", tab, "gaps")
  tab = each(lambda ds, x, g, f: coverage(x, f))
  put("Days, fits and held-out expiries", tab, "coverage")
  bad = each(
    lambda ds, x, g, f: f[~f.ok & (f.error != "two expiries at one time")]
  )
  cols = ["day", "underlying", "clock", "design", "fit", "error"]
  put(
    "Failed fits",
    bad.reset_index("data")[["data", *cols]].reset_index(drop=True),
    "failed",
    False,
  )
  (dest / "RULES.md").write_text("\n".join(md))
  print(f"wrote {dest}")
