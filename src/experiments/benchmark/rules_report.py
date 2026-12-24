"""Tables and claims of the comparison of the rules between expiries.

Reads the runs results/rules-DATASET (rules_run.py) and writes one CSV per
table and RULES.md, never into the repository. docs/paper/protocol.md states
the claims, their pass rules and what each table is for; `claims`, `second` and
`third` evaluate those of its three rounds.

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
from .rules_run import TABLES

RULE, BASE = "rays", "strike"
ORDER = [*RULES, "library"]
DESIGNS = ["one-out", "monthlies", "thin-0.4", "thin-0.8"]
BOOT, SEED = 10_000, 0
# Pass rules of the claims.
GAIN = 0.10  # (a) thinned chains, beyond SHORT: this share below BASE
TIE = 0.005  # (b) full chain: half-spreads from BASE
CLOCK = 0.5  # (d) full SPX chain: trading over calendar time
SHORT = 14.01  # days; 14 days and a rounding margin
EVEN = 1.5  # exponent of the skew below which RULE beats BASE (`exponents`)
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
  """The tables errors, gaps, fits and smiles of a data set's run."""
  d = Path(results) / f"rules-{dataset}"
  x, g, f, s = (pd.read_parquet(d / f"{name}.parquet") for name in TABLES)
  for t in (x, s):
    t["maturity"] = pd.cut(t["T"] * 365, *MATURITY[:1], labels=MATURITY[1])
  x["beyond"] = x["T"] * 365 > SHORT
  x["width"] = pd.cut(
    0.5 * np.log(x["T1"] / x["T0"]), WIDTH[0], labels=WIDTH[1]
  )
  return x, g, f, s


def main_clock(x):
  return "trading" if (x.clock == "trading").any() else "calendar"


def is_spx(x):
  return (x.underlying == "SPX").all()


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


def far_errors(x):
  """Errors beyond SHORT with the level a power of the clock. `usual` is BASE
  with the linear one; the columns after it compare RULE with it."""
  x = x[x.beyond]
  c = {
    design: compare(g, value="power", against="err")
    for design, g in x.groupby("design", observed=True)
  }
  keep = ["change", "change_lo95", "change_hi95", "better"]
  out = table(x, "power").assign(usual=table(x)[BASE])
  return out.join(pd.DataFrame(c).T[keep])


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


def compare(x, rule=RULE, base=BASE, value="err", against=None):
  """The paired comparison of two rules on the rows x, both with the level
  `value`, or the second one with the level `against`."""
  d = daily(x, value)[[rule]].dropna()
  d = d.join(daily(x, against or value)[base].rename("base"), how="inner")
  d = d.dropna()
  a, b = d[rule].to_numpy(), d.base.to_numpy()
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


def clocks(x, value="err"):
  """RULE on the full chain under both clocks, on the days with both."""
  x = x[(x.design == "one-out") & (x.fit == "lscw") & (x.rule == RULE)]
  x = x.assign(rule=x.clock.map({"trading": RULE, "calendar": BASE}))
  c = compare(x, value=value)
  return {
    {RULE: "trading", BASE: "calendar"}.get(k, k): v for k, v in c.items()
  }


def line(claim, on, c, rule, ok):
  """One claim: where, the comparison behind it, its pass rule, the outcome."""
  keep = ("diff", "lo95", "hi95", "change", "days", "better", "weeks")
  c = {k: c.get(k) for k in (RULE, BASE, *keep)}
  return dict(claim=claim, on=on, **c, pass_rule=rule, passed=bool(ok))


def gain(claim, main, spx, **level):
  """On thinned chains, beyond SHORT: RULE is GAIN better than BASE."""
  # Chains that trade around the clock are spaced by about 0.3 as they are.
  for design in ("thin-0.4", "thin-0.8") if spx else ("thin-0.8",):
    c = compare(main[(main.design == design) & main.beyond], **level)
    ok = c["change"] <= -GAIN and c["hi95"] < 0
    rule = f"change <= -{GAIN:.0%} and hi95 < 0"
    yield line(claim, f"{design}, beyond 14 days", c, rule, ok)


def safe(claim, g):
  """The conditions of the theorem hold in every gap, and no average along
  rays shows arbitrage."""
  t = checks(g)
  bad = t[["conditions_fail", "negative_density", "calendar_violation"]]
  on = f"{int(t.gaps.sum())} gaps, {int(bad.sum().sum())} failures"
  return line(claim, on, {}, "none", not bad.any(axis=None))


def claims(x, g, fit="lscw"):
  """The primary claims (a) to (d) on one data set, with their outcome."""
  spx = is_spx(x)
  main = x[(x.clock == main_clock(x)) & (x.fit == fit)]
  rows = list(gain("a", main, spx))
  c = compare(main[main.design == "one-out"])
  ok = abs(c["diff"]) <= TIE if spx else c["diff"] <= TIE
  rule = f"|diff| <= {TIE}" if spx else f"diff <= {TIE}"
  rows.append(line("b", "full chain", c, rule, ok))
  rows.append(safe("c", g[g.fit == fit]))
  if spx and fit == "lscw":
    c = clocks(x)
    ok = c["trading"] <= CLOCK * c["calendar"]
    c = {RULE: c["trading"], BASE: c["calendar"], **c}
    rule = f"trading <= {CLOCK} x calendar"
    on = "full chain, trading against calendar time"
    rows.append(line("d", on, c, rule, ok))
  return pd.DataFrame(rows)


def second(x, g, fit="lscw"):
  """The claims (2a) to (2d) of the second round. RULE has the at-the-money
  level that is a power of the clock. BASE has the linear one in (2a) and
  (2c), which is the usual rule, and the same level as RULE in (2b)."""
  spx = is_spx(x)
  main = x[(x.clock == main_clock(x)) & (x.fit == fit)]
  usual = dict(value="power", against="err")
  rows = [
    *gain("2a", main, spx, **usual),
    *gain("2b", main, spx, value="power"),
  ]
  full, on = main[main.design == "one-out"], "full chain"
  if not spx:
    full, on = full[full.beyond], "full chain, beyond 14 days"
  c = compare(full, **usual)
  rows.append(line("2c", on, c, f"diff <= {TIE}", c["diff"] <= TIE))
  rows.append(safe("2d", g[g.fit == fit]))
  return pd.DataFrame(rows)


def third(x, g, fit="lscw"):
  """The claims (3a) to (3d) of the third round, on one coin, with the levels
  of the second one and all maturities: the clock with slower weekends beats
  the calendar within SHORT, and on that clock RULE beats the usual rule and
  BASE at the same level, on the full chain and on the thinnest one."""
  main = x[(x.clock == "trading") & (x.fit == fit)]
  rule = f"change <= -{GAIN:.0%} and hi95 < 0"

  def better(claim, on, c):
    ok = c["change"] <= -GAIN and c["hi95"] < 0
    return line(claim, on, c, rule, ok)

  rows = []
  if fit == "lscw":  # the only fit in calendar time
    c = clocks(x[~x.beyond], "power")
    c = {RULE: c["trading"], BASE: c["calendar"], **c}
    on = "full chain, within 14 days, trading against calendar time"
    rows.append(better("3a", on, c))
  for claim, against in (("3b", "err"), ("3c", "power")):
    for design, on in (("one-out", "full chain"), ("thin-0.8", "thin-0.8")):
      c = compare(main[main.design == design], value="power", against=against)
      rows.append(better(claim, on, c))
  rows.append(safe("3d", g[g.fit == fit]))
  return pd.DataFrame(rows)


def level_errors(x):
  """Error of the at-the-money volatility of the held-out expiries, in
  percent, under the two levels: mean, mean size and share above the
  market's, over expiries."""
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "design", "e"])
  parts = {}
  for name, col in (("linear", "level"), ("power", "power_level")):
    e = 50 * np.log(one[col] / one.own_level)
    parts |= {f"{name}_mean": e, f"{name}_size": e.abs(), f"{name}_high": e > 0}
  g = one.assign(**parts).groupby(["design", "maturity"], observed=True)
  return g[list(parts)].mean().assign(expiries=g.size())


def exponent(t):
  """The slope of log |V V'(0)| against log V(0) over the smiles t, or nan
  with fewer than four of them or slopes of both signs."""
  if len(t) < 4 or abs(np.sign(t.slope).sum()) < len(t):
    return np.nan
  a = np.log(t.atm)
  return np.polyfit(a, a + np.log(t.slope.abs()), 1)[0]


def exponents(s, fit="lscw"):
  """The exponent g in V V'(0) ~ V(0)^g across the expiries of a day, by
  class of maturity (`exponent`), averaged over days. At the money and for a
  narrow gap, RULE has the smaller error in the slope of the smile if
  g < EVEN, and BASE if g > EVEN."""
  s = s[(s.clock == main_clock(s)) & (s.fit == fit)]
  by = ["underlying", "maturity", "day"]
  d = s.groupby(by, observed=True)[["atm", "slope"]].apply(exponent)
  d = d.dropna().rename("g").reset_index()
  rows = {}
  for key, t in d.groupby(by[:2], observed=True):
    b = bootstrap(t.g, 0 * t.g, iso_week([f"_{day}T" for day in t.day]))
    ends = {k: b[k] for k in ("lo95", "hi95")}
    rows[key] = dict(g=t.g.mean(), **ends, below=(t.g < EVEN).mean())
    rows[key]["days"] = len(t)
  at = pd.MultiIndex.from_tuples(rows, names=by[:2])  # empty on short chains
  return pd.DataFrame(rows.values(), at)


def chords(a, a0, a1, b0, b1):
  """The skew at the level a under BASE and RULE, between two expiries with
  the levels a0 and a1 and with b = V V'(0) equal to b0 and b1: b is linear in
  V(0)^2 under BASE and in V(0) under RULE."""
  u = (a - a0) / (a1 - a0)
  w = u * (a + a0) / (a1 + a0)
  return {r: ((1 - q) * b0 + q * b1) / a for r, q in ((BASE, w), (RULE, u))}


def skews(x, s, fit="lscw"):
  """Error of the skew V'(0) at the held-out expiries, in percent, with
  their own level: median and mean size, by design and maturity. The smiles
  come from the fit to every expiry. `_curve` is the median that a smooth
  curve predicts, the quadratic of log |b| in log V(0) over the day's
  expiries, with b = V V'(0) (`chords`)."""
  s = s[(s.clock == main_clock(s)) & (s.fit == fit) & (s.slope < 0)]
  curve = {}
  for key, t in s.groupby("snapshot"):
    if len(t) > 6:
      a = np.log(t.atm)
      curve[key] = np.polyfit(a, a + np.log(-t.slope), 2)
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "design", "e"])
  one = one[one.snapshot.isin(curve.keys())]
  at = s.set_index(["snapshot", "T"])[["atm", "slope"]]
  ends = [
    at.reindex(pd.MultiIndex.from_frame(one[["snapshot", t]])).to_numpy().T
    for t in ("T", "T0", "T1")
  ]
  (a, m), (a0, m0), (a1, m1) = ends
  c = np.array([curve[key] for key in one.snapshot]).reshape(-1, 3).T

  def smooth(a):
    return -np.exp(np.polyval(c, np.log(a)))

  got = chords(a, a0, a1, a0 * m0, a1 * m1)
  told = chords(a, a0, a1, smooth(a0), smooth(a1))
  parts = {}
  for r in (BASE, RULE):
    parts[r] = 100 * (got[r] / m - 1)
    parts[f"{r}_curve"] = 100 * (told[r] * a / smooth(a) - 1)
  inside = (a0 < a) & (a < a1)
  g = one.assign(**parts)[inside].groupby(["design", "maturity"], observed=True)
  size = g[[BASE, RULE]].agg(lambda e: e.abs().mean()).add_suffix("_size")
  return g[list(parts)].median().join(size).assign(expiries=g.size())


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

  tab = each(lambda ds, x, g, f, s: claims(x, g)).reset_index("data")
  put("Primary claims", tab.reset_index(drop=True), "claims", False)
  tab = each(lambda ds, x, g, f, s: second(x, g)).reset_index("data")
  put("Claims of the second round", tab.reset_index(drop=True), "second", False)
  coins = [
    ds
    for ds, (x, *_) in data.items()
    if main_clock(x) == "trading" and not is_spx(x)
  ]
  for fit, name in (("lscw", "third"), ("cvi", "third_cvi")):
    if coins:
      tab = [third(*data[ds][:2], fit).assign(data=ds) for ds in coins]
      put(f"Claims of the third round, {fit}", pd.concat(tab), name, False)
  years = [
    claims(x[x.day.str[:4] == y], g[g.day.str[:4] == y])
    .assign(data=ds, year=y)
    .set_index(["data", "year"])
    for ds, (x, g, *_) in data.items()
    if x.day.str[:4].nunique() > 1
    for y in sorted(x.day.str[:4].unique())
  ]
  if years:
    tab = pd.concat(years).reset_index()
    put("The claims year by year (secondary)", tab, "claims_year", False)
  for fit in ("lscw", "cvi"):
    tab = each(lambda ds, x, g, f, s, fit=fit: table(main_rows(x, fit)))
    put(f"Error at held-out expiries, {fit}", tab, f"accuracy_{fit}")
  tab = each(
    lambda ds, x, g, f, s: table(main_rows(x), by=("design", "maturity"))
  )
  put("Error by maturity", tab, "maturity")
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x)))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}", tab, "paired", False)
  lose = tab[tab.lo95 > 0].reset_index(drop=True)
  put(f"Where {RULE} is worse than {BASE}", lose, "losses", False)
  others = [r for r in ORDER if r not in (RULE, BASE)]
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x), others))
  tab = tab[tab.level.isin(["all", "beyond 14d"])]
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus the other rules", tab, "paired_others", False)
  tab = each(lambda ds, x, g, f, s: table(main_rows(x), "own"))
  put("Error with the held-out expiry's own level (shape)", tab, "shape")
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x), value="own"))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}, own level", tab, "paired_shape", False)
  tab = each(lambda ds, x, g, f, s: table(main_rows(x), "power"))
  put("Error with the level a power of time", tab, "power")
  by = ("design", "maturity")
  tab = each(lambda ds, x, g, f, s: table(main_rows(x), "power", by))
  put("Error by maturity, the level a power of time", tab, "power_maturity")
  far = each(lambda ds, x, g, f, s: far_errors(main_rows(x)))
  put("Error beyond 14 days, the level a power of time", far, "power_far")
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x), value="power"))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}, both that level", tab, "paired_power", False)
  tab = each(lambda ds, x, g, f, s: level_errors(main_rows(x)))
  put("Error of the at-the-money volatility, in percent", tab, "level")
  tab = each(lambda ds, x, g, f, s: exponents(s))
  put("Exponent of the skew", tab, "exponents")
  tab = each(lambda ds, x, g, f, s: skews(main_rows(x), s))
  put("Error of the skew with the own level, in percent", tab, "skew")
  tab = each(
    lambda ds, x, g, f, s: table(main_rows(x), by=("design", "region"))
  )
  put("Error by region of strikes", tab, "region")
  tab = each(lambda ds, x, g, f, s: table(main_rows(x), by=("design", "width")))
  put("Error by width of the gap in log sqrt(T)", tab, "width")
  spx = {ds: v for ds, v in data.items() if main_clock(v[0]) == "trading"}
  if spx:
    tab = pd.DataFrame({ds: clocks(v[0]) for ds, v in spx.items()}).T
    put(f"{RULE} on the full chain, by clock", tab, "clock")
  tab = each(lambda ds, x, g, f, s: claims(x, g, "cvi")).reset_index("data")
  tab = tab.reset_index(drop=True)
  put("The claims with CVI as the fit (secondary)", tab, "claims_cvi", False)
  tab = each(lambda ds, x, g, f, s: second(x, g, "cvi")).reset_index("data")
  tab = tab.reset_index(drop=True)
  put("The second claims with CVI (secondary)", tab, "second_cvi", False)
  tab = each(lambda ds, x, g, f, s: checks(g), ("data", "fits"))
  put("Conditions of the theorem and arbitrage", tab, "gaps")
  tab = each(lambda ds, x, g, f, s: coverage(x, f))
  put("Days, fits and held-out expiries", tab, "coverage")
  bad = each(
    lambda ds, x, g, f, s: f[~f.ok & (f.error != "two expiries at one time")]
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
