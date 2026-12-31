"""Tables of the comparison of the rules between expiries.

Reads the runs results/rules-DATASET (rules_run.py), with the finer search
results/rules-log-DATASET.parquet (rules_log.py), and writes one CSV per table
and RULES.md, never into the repository. The tables on local volatilities
and on products need the runs results/rules-local-DATASET.parquet and
results/rules-money-DATASET.parquet (rules_money.py), and a table for which a
run has no columns is left out. The tables have the smiles of the main fit
(rules_run.MAIN), if they do not say otherwise, and those whose names end with
that of SECOND repeat a table with the second one.

The error of a rule on one day is its mean over the held-out quotes of that
day, and a table averages it over days. A
paired difference is the mean over days of the daily differences. Intervals
are 95% percentile intervals over BOOT resamples of blocks of WEEKS whole ISO
weeks, each drawn from its own numpy default_rng(SEED).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .report import fmt
from .rules import RULES
from .rules_money import summary
from .rules_run import MAIN, SECOND, TABLES

RULE, BASE = "rays", "strike"
ORDER = [*RULES]
DESIGNS = ["one-out", "monthlies", "cycle", "thin-0.4", "thin-0.8"]
BOOT, SEED = 10_000, 0
# Weeks that the resamples draw together. The differences between two rules in
# neighboring weeks have correlations of about 0.6, so single weeks give
# standard errors that are too small.
WEEKS = 4
SHORT = 14.01  # days; 14 days and a rounding margin
SIZES = (1e-9, 1e-3, 1e-2)  # of the violations that `distinct` counts
EVEN = 1.5  # exponent of the skew below which RULE beats BASE (`exponents`)
FLAT = 0.01  # a smaller skew, relative to the median size, counts as zero
# The columns of the errors by at-the-money level (rules_run.score): with the
# total variance linear in time, where BASE is the usual rule, and with that of
# the hidden expiry itself. Every table compares rules that have the same level.
# The runs also have a third column, `power`, which nothing reads.
LEVELS = {"linear": "err", "own": "own"}
MATURITY = (
  [0, SHORT, 60, 180, np.inf],
  ["0-14d", "14-60d", "60-180d", ">180d"],
)
# Width of a gap between kept expiries, in log sqrt(T).
WIDTH = (
  [0, 0.1, 0.2, 0.4, 0.8, np.inf],
  ["<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.8", ">0.8"],
)


def cycles(x):
  """The rows x with the designs cycle-1 to cycle-3 under one name, `cycle`, and
  the design of each row in the column `part`: the error of a day is the mean of
  those of its parts (`daily`)."""
  name = x.design.str.replace(r"^cycle-\d$", "cycle", regex=True)
  return x.assign(part=x.design, design=name)


def finer(g, path):
  """The checks g of neighboring smiles with the falls of the total variance of
  the rule `white` that rules_log.py has written to the file `path`. The search
  of rules.densities misses some of those next to a strike where two smiles
  meet, so a report without this file would count too few."""
  at = ["snapshot", "symbol", "announcement", "window", "day"]
  at = [c for c in (*at, "design", "fit", "T0", "T1") if c in g]
  log = pd.read_parquet(path, columns=[*at, "growth"]).set_index(at).growth
  low = log.reindex(pd.MultiIndex.from_frame(g[at])).to_numpy()
  names = [c for c in ("growth_white", "growth_inner_white") if c in g]
  return g.assign(**{c: np.fmin(g[c], low) for c in names})


def load(results, dataset):
  """The tables errors, gaps (`finer`), fits and smiles of a data set's run."""
  d = Path(results) / f"rules-{dataset}"
  x, g, f, s = (pd.read_parquet(d / f"{name}.parquet") for name in TABLES)
  g = finer(g, Path(results) / f"rules-log-{dataset}.parquet")
  x = cycles(x)
  for t in (x, s):
    t["maturity"] = pd.cut(t["T"] * 365, *MATURITY[:1], labels=MATURITY[1])
  x["beyond"] = x["T"] * 365 > SHORT
  x["width"] = pd.cut(
    0.5 * np.log(x["T1"] / x["T0"]), WIDTH[0], labels=WIDTH[1]
  )
  return x, g, f, s


def load_local(results, dataset):
  """The rows of rules_money.local, which are the rules' errors with sign, for
  all fits."""
  v = pd.read_parquet(Path(results) / f"rules-local-{dataset}.parquet")
  return cycles(v).assign(beyond=True)


def sizes(v):
  """The rows of `load_local` with errors as in the table errors."""
  return v.assign(**{c: v[c].abs() for c in LEVELS.values()})


def daily(x, value="err", by=()):
  """Mean error over quotes: rows are days (within the levels of `by`),
  columns are the rules of x. A day with an error that is missing has none.
  With a column `part` (`cycles`), the mean is first taken by part."""
  n = "n_vol" if value.startswith("vol_") else "n"
  at, part = [*by, "day"], [c for c in ("part",) if c in x]
  g = x.groupby([*at, *part, "rule"], observed=True)[[value, n]]
  g = g.sum(skipna=False)
  d = (g[value] / g[n]).unstack("rule")
  if part:
    g = d.groupby(level=at, observed=True)
    d = g.mean().where(d.notna().groupby(level=at, observed=True).all())
  return d[[r for r in ORDER if r in d]]


def table(x, value="err", by=("design",)):
  """Mean over days of the daily errors, per level of `by`, with the days
  and quotes behind it."""
  by = list(by)
  out = daily(x, value, by).groupby(level=by, observed=True).mean()
  one = x[x.rule == RULE].groupby(by, observed=True)
  return out.assign(days=one.day.nunique(), quotes=one.n.sum())


def by_level(make):
  """The tables make(column) for each of LEVELS, one below the other."""
  return pd.concat({v: make(c) for v, c in LEVELS.items()}, names=["level"])


def far_errors(x):
  """Errors beyond SHORT by level and design. The columns after those of the
  rules compare RULE with BASE."""
  x = x[x.beyond]
  keep = ["change", "change_lo95", "change_hi95", "better"]

  def one(value):
    c = {
      design: compare(g, value=value)
      for design, g in x.groupby("design", observed=True)
    }
    return table(x, value).join(pd.DataFrame(c).T[keep])

  return by_level(one)


def bootstrap(a, b, block, n=BOOT, seed=SEED):
  """The mean of a - b and the change mean(a) / mean(b) - 1 over days, with
  their 95% percentile intervals from resampled whole blocks. `block` numbers
  that of each day (`blocks`)."""
  w = np.unique(block, return_inverse=True)[1]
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


def blocks(days, size=1):
  """The block of `size` ISO weeks of each day YYYYMMDD, from the first on."""
  day = pd.to_datetime(pd.Series(days), format="%Y%m%d")
  week = (day - pd.Timestamp("1970-01-05")).dt.days // 7  # that is a Monday
  return ((week - week.min()) // size).to_numpy()


def standard_error(a, block=WEEKS, n=BOOT, seed=SEED):
  """The standard error of the mean of the errors a by day: its standard
  deviation over resamples like those of `versus`."""
  a = a.dropna()
  w = np.unique(blocks(a.index, block), return_inverse=True)[1]
  total, days = np.bincount(w, a), np.bincount(w)
  draw = np.random.default_rng(seed).integers(0, len(days), (n, len(days)))
  return float((total[draw].sum(axis=1) / days[draw].sum(axis=1)).std())


def diebold_mariano(a, b, block=WEEKS):
  """The test of Diebold and Mariano (1995) that two rules have the same mean
  error, from their errors a and b by day, on the days with both. The statistic
  is the mean difference over its `standard_error`, and `p` is two-sided, from
  Student's t with one degree of freedom less than there are blocks."""
  d = (a - b).dropna()
  se = standard_error(d, block) if len(d) else np.nan
  df = len(set(blocks(d.index, block))) - 1 if len(d) else 0
  t = d.mean() / se if se > 0 else np.nan
  p = 2 * stats.t.sf(abs(t), df) if df > 0 else np.nan
  return dict(diff=d.mean(), se=se, t=t, df=df, p=p)


def versus(a, b, block=WEEKS):
  """The paired comparison of two rules by their errors a and b by day, on the
  days with both. `weeks` counts the blocks that the intervals resample, of
  `block` weeks each. Without such a day all is nan."""
  rule, base = a.name, b.name
  d = pd.DataFrame(dict(a=a, b=b)).dropna()
  if not len(d):
    ends = ("lo95", "hi95", "change_lo95", "change_hi95")
    nothing = dict.fromkeys((rule, base, "diff", "change", *ends), np.nan)
    return nothing | dict(days=0, better=0, weeks=0)
  a, b, weeks = d.a.to_numpy(), d.b.to_numpy(), blocks(d.index, block)
  return dict(
    {rule: a.mean(), base: b.mean()},
    **bootstrap(a, b, weeks),
    days=len(d),
    better=int((a < b).sum()),
    weeks=len(set(weeks)),
  )


def pooled(chains, rule, base, block=WEEKS, n=BOOT, seed=SEED):
  """The change of the error from `base` to `rule` over several chains: the
  geometric mean of the ratios of their mean errors, minus 1, with its 95%
  percentile interval. `chains` is a list of tables with a row for each day
  and a column for each rule. The blocks of the calendar are drawn for all of
  them together, since the chains share days and markets."""
  chains = [c[[rule, base]].dropna() for c in chains]
  where = blocks(np.concatenate([c.index for c in chains]), block)
  m = where.max() + 1
  draw = np.random.default_rng(seed).integers(0, m, (n, m))
  log, resampled, start = 0.0, 0.0, 0
  for c in chains:
    w = where[start : start + len(c)]
    start += len(c)
    a, b = (np.bincount(w, c[r], m) for r in (rule, base))
    log += np.log(a.sum() / b.sum()) / len(chains)
    ratio = a[draw].sum(axis=1) / b[draw].sum(axis=1)
    resampled += np.log(ratio) / len(chains)
  low, high = np.expm1(np.percentile(resampled, [2.5, 97.5]))
  return dict(change=np.expm1(log), change_lo95=low, change_hi95=high)


def compare(x, rule=RULE, base=BASE, value="err", block=WEEKS):
  """`versus` for two rules on the rows x, both with the errors `value`."""
  d = daily(x, value).reindex(columns=[rule, base])
  return versus(d[rule], d[base], block)


def overall(x):
  """Rows of a design: all, and those beyond 14 days."""
  yield "all", "all", x
  yield "maturity", "beyond 14d", x[x.beyond]


def strata(x):
  """`overall`, and the classes of maturity, strike and gap width."""
  yield from overall(x)
  for by in ("maturity", "region", "width"):
    for level, g in x.groupby(by, observed=True):
      yield by, level, g


def paired(x, others=(BASE,), value="err", parts=strata):
  """RULE minus each of `others`, by design and stratum."""
  rows = []
  for design in DESIGNS:
    d = x[x.design == design]
    if not len(d):
      continue
    for by, level, g in parts(d):
      errors = daily(g, value)
      for base in others:
        c = versus(errors[RULE], errors[base].rename("base"))
        rows.append(
          dict(design=design, stratum=by, level=level, against=base, **c)
        )
  return pd.DataFrame(rows)


def levels(x, unit=""):
  """RULE against BASE beyond SHORT by design, for each of LEVELS. unit: "" for
  half-spreads, "vol_" for points of volatility, "in_" for the share of the
  quotes whose spread contains the price."""
  rows = {
    (design, level): compare(g, value=unit + c)
    for design, g in x[x.beyond].groupby("design", observed=True)
    for level, c in LEVELS.items()
  }
  at = pd.MultiIndex.from_tuples(rows, names=["design", "level"])
  return pd.DataFrame(rows.values(), at)


def against(x, unit=""):
  """RULE against every other rule with the same level, for each of LEVELS, by
  design, beyond and within SHORT. unit as in `levels`, or "mid_" for the
  distance to the mid in half-spreads."""
  rows = {}
  for (design, far), g in x.groupby(["design", "beyond"], observed=True):
    span = "beyond 14d" if far else "within 14d"
    for level, c in LEVELS.items():
      errors = daily(g, unit + c)
      for r in errors.columns.drop(RULE):
        at = level, design, span, r
        rows[at] = versus(errors[RULE], errors[r].rename("base"))
  names = ["level", "design", "span", "against"]
  at = pd.MultiIndex.from_tuples(rows, names=names)
  return pd.DataFrame(rows.values(), at).sort_index()


def gains(x, block=WEEKS):
  """RULE against BASE for each of LEVELS: the columns have the name of the
  level, as in `linear` for the change, with its interval in `linear_lo95` and
  `linear_hi95`, and `strike_linear`, `rays_linear` and `better_linear`."""
  out = {}
  for level, value in LEVELS.items():
    c = compare(x, value=value, block=block)
    out |= {level: c["change"]}
    out |= {f"{level}_{end}": c[f"change_{end}"] for end in ("lo95", "hi95")}
    out |= {f"{r}_{level}": c[r] for r in (BASE, RULE, "better")}
  return out | dict(days=c["days"], blocks=c["weeks"])


def one_each(x):
  """The rows x with every held-out expiry, not every quote, counting once."""
  at = ["snapshot", "fit", "part", "e", "rule"]
  n = x.groupby(at).n.transform("sum")
  return x.assign(**{c: x[c] / n for c in ("n", *LEVELS.values())})


def robust(x):
  """`gains` beyond SHORT by design: as in the other tables, and with one
  choice changed at a time. x has all fits."""
  x = x[x.beyond]
  main = x[x.fit == MAIN]
  cases = {
    "as scored": (main, WEEKS),
    "one weight per expiry": (one_each(main), WEEKS),
    "single weeks": (main, 1),
    "blocks of 13 weeks": (main, 13),
    "second fit": (x[x.fit == SECOND], WEEKS),
    "no fit": (x[x.fit == "none"], WEEKS),
  }
  rows = {
    (design, case): gains(g, block)
    for case, (part, block) in cases.items()
    for design, g in part.groupby("design", observed=True)
  }
  names = pd.MultiIndex.from_tuples(rows, names=["design", "case"])
  out = pd.DataFrame(rows.values(), names)
  return out.loc[[d for d in DESIGNS if d in out.index]]


def checks(g):
  """Gaps, those where the condition of the theorem fails between the quotes of
  both smiles, and those where the averages of the rule have a negative density
  there (`ok_quoted` of rules.conditions, `inner_rays` of rules.densities);
  those where either does at any strike, `any_condition` and `any_density`; and
  the margins (rules.conditions, rules.violations). Where the two smiles are in
  order, so are their averages. `crossing` counts the gaps whose smiles cross at
  some strike."""

  def one(x):
    return pd.Series(
      dict(
        gaps=len(x),
        conditions_fail=int((~x.ok_quoted).sum()),
        negative_density=int((x[f"inner_{RULE}"] < -1e-9).sum()),
        any_condition=int((~x.ok).sum()),
        any_density=int((x.g < -1e-9).sum()),
        crossing=int((x.order < -1e-9).sum()),
        near_max=x.near.max(),
        g_min=x.g.min(),
        order_min=x.order.min(),
      )
    )

  return pd.DataFrame({fit: one(x) for fit, x in g.groupby("fit")}).T


def densities(g):
  """For each rule that averages at a common coordinate, over the pairs of
  neighboring smiles g: `pairs`, those where the average has a negative
  density at some weight (`negative`), those of them where this strike is
  inside the quotes of both (`quoted`), the least of Durrleman's g, and how
  near to the money one is negative, in units of V(0)."""
  rows = {}
  for r in ORDER:
    if f"g_{r}" in g:
      bad = g[f"g_{r}"] < -1e-9
      rows[r] = dict(
        pairs=int(g[f"g_{r}"].notna().sum()),
        negative=int(bad.sum()),
        quoted=int((bad & g[f"quoted_{r}"].astype(bool)).sum()),
        least=g[f"g_{r}"].min(),
        nearest=g[f"z_{r}"][bad].abs().min(),
      )
  return pd.DataFrame(rows).T


def distinct(g):
  """The violations of each rule over the pairs of neighboring smiles g, without
  repeats: two expiries of one snapshot count once, whatever the fits and
  designs in which they are neighbors.

  `what` is `density` for the least g, or `growth` for the least growth of the
  total variance in time (rules.densities). `where` is `everywhere`; `quoted`
  for the pairs of smiles whose least value is at quoted strikes; or `inner`
  for the least value at quoted strikes, if the run has it. `rows` counts the
  pairs of smiles with a violation, as `densities` does. The columns after it
  count the distinct pairs of expiries whose least value is below minus each of
  SIZES, `least` is the least of all, and `of` the number of distinct
  pairs."""
  at = [c for c in ("snapshot", "symbol", "day", "T0", "T1") if c in g]
  pair, rows = g.groupby(at).ngroup(), {}
  for r in ORDER:
    parts = {}
    if f"g_{r}" in g:
      least = g[f"g_{r}"]
      parts["density", "everywhere"] = least
      parts["density", "quoted"] = least.where(g[f"quoted_{r}"].astype(bool))
    for col, *part in (
      ("inner", "density", "inner"),
      ("growth", "growth", "everywhere"),
      ("growth_inner", "growth", "inner"),
    ):
      if f"{col}_{r}" in g:
        parts[tuple(part)] = g[f"{col}_{r}"]
    for part, x in parts.items():
      low = x.groupby(pair).min()
      rows[(r, *part)] = dict(
        rows=int((x < -SIZES[0]).sum()),
        **{f"below {size:g}": int((low < -size).sum()) for size in SIZES},
        least=low.min(),
        of=len(low),
      )
  names = pd.MultiIndex.from_tuples(rows, names=["rule", "what", "where"])
  return pd.DataFrame(rows.values(), names)


def surfaces(g, by=("fit", "design")):
  """The share of the days on which a rule has a violation, for each fit and
  design in g, the pairs of neighboring smiles: a whole surface fails if one of
  its pairs does. The columns are named as the parts and the SIZES of
  `distinct`, `inner` being nan for a run without it."""
  day = [c for c in ("snapshot", "symbol", "day") if c in g]
  names = {
    ("density", "everywhere"): "g",
    ("density", "inner"): "inner",
    ("growth", "everywhere"): "growth",
    ("growth", "inner"): "growth_inner",
  }
  parts = {}
  for r in ORDER:
    found = {k: f"{c}_{r}" for k, c in names.items() if f"{c}_{r}" in g}
    if found:
      least = g.groupby([*by, *day], observed=True)[[*found.values()]].min()
      parts[r] = pd.DataFrame(
        {
          " ".join((*what, f"below {size:g}")): (least[c] < -size)
          .groupby([*by])
          .mean()
          for what, c in found.items()
          for size in SIZES[:2]
        }
      )
      parts[r].insert(0, "days", least.groupby([*by]).size())
  tab = pd.concat(parts, names=["rule"])
  return tab.reorder_levels([*by, "rule"]).sort_index(level=[*by])


def reach(g):
  """By fit, over the pairs of neighboring smiles g, the largest V^2 - k V V'
  between the end knots (`near`), up to the last ray on which one smile is not
  straight yet (`reach`), and on the quoted rays (rules.conditions)."""
  g = g.groupby("fit")
  return g[["near", "reach", "reach_quoted"]].max().assign(pairs=g.size())


def unpriced(x):
  """The hidden expiries with a quote that a rule could not price, for each of
  LEVELS. The means of the rule leave out their days (`daily`)."""
  cols, by = [*LEVELS.values()], ["fit", "design", "rule"]
  x = x[x[cols].isna().any(axis=1)]
  each = x[cols].isna().groupby([x[c] for c in (*by, "snapshot", "e")])
  return each.any().groupby(by).sum()


def every_rule(x, g):
  """By level, one row a rule: its errors beyond SHORT by design; the hidden
  expiries behind them that are `unpriced`; and its `densities` over the pairs
  g."""
  x = x[x.beyond]
  bad = densities(g)

  def one(value):
    out = daily(x, value, ["design"]).groupby("design", observed=True).mean().T
    out = out[[d for d in DESIGNS if d in out]].rename_axis("rule")
    lost = unpriced(x)[value].groupby("rule").sum()
    out["unpriced"] = lost.reindex(out.index, fill_value=0)
    return out.join(bad) if len(bad) else out

  return by_level(one)


def level_errors(x):
  """Error of the at-the-money volatility of the held-out expiries, in percent,
  if the total variance is linear in time: mean, mean size and share above the
  market's, over expiries, by maturity and beyond SHORT."""
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "part", "e"])
  e = 50 * np.log(one.level / one.own_level)
  one = one.assign(mean=e, size=e.abs(), high=e > 0)
  one = pd.concat([one, one[one.beyond].assign(maturity="beyond 14d")])
  g = one.groupby(["design", "maturity"], observed=True, sort=False)
  return g[["mean", "size", "high"]].mean().assign(expiries=g.size())


def skewed(s, fit=MAIN):
  """The smiles s of a fit without those whose skew V'(0) is practically zero:
  less than FLAT times its median size over all of them. An error relative to
  such a skew says nothing, and neither does its logarithm."""
  s = s[s.fit == fit]
  size = s.slope.abs()
  return s[size >= FLAT * size.median()]


def exponent(t):
  """The slope of log |V V'(0)| against log V(0) over the smiles t, or nan
  with fewer than four of them or slopes of both signs."""
  if len(t) < 4 or abs(np.sign(t.slope).sum()) < len(t):
    return np.nan
  a = np.log(t.atm)
  return np.polyfit(a, a + np.log(t.slope.abs()), 1)[0]


def exponents(s, fit=MAIN):
  """The exponent g in V V'(0) ~ V(0)^g across the expiries of a day, by
  class of maturity (`exponent`), averaged over days, from the smiles that have
  a skew (`skewed`), with its standard error `se`. At the money and for a narrow
  gap, RULE has the smaller error in the slope of the smile if g < EVEN, and
  BASE if g > EVEN."""
  s = skewed(s, fit)
  by = ["underlying", "maturity", "day"]
  d = s.groupby(by, observed=True)[["atm", "slope"]].apply(exponent)
  d = d.dropna().rename("g").reset_index()
  rows = {}
  for key, t in d.groupby(by[:2], observed=True):
    b = bootstrap(t.g, 0 * t.g, blocks(t.day, WEEKS))
    ends = {k: b[k] for k in ("lo95", "hi95")}
    se = standard_error(t.set_index("day").g)
    rows[key] = dict(g=t.g.mean(), se=se, **ends, below=(t.g < EVEN).mean())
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


def skew_errors(x, s, fit=MAIN):
  """The relative error of the skew V'(0) in percent at hidden expiries, under
  BASE and RULE with each of LEVELS: the rows x with their snapshot, T, T0 and
  T1, and the columns RULE_LEVEL. The smiles s come from the fit to every
  expiry. `atm`, `atm0` and `atm1` are V(0) at the three expiries, and `at` is
  the position between the two neighbors on the scale of log V(0).

  Left out are the expiries whose own skew or that of a neighbor is not negative
  or is practically zero (`skewed`), and those whose V(0) is not between those
  of the neighbors."""
  s = skewed(s, fit)
  s = s[s.slope < 0].set_index(["snapshot", "T"])[["atm", "slope"]]
  (a, m), (a0, m0), (a1, m1) = (
    s.reindex(pd.MultiIndex.from_frame(x[["snapshot", t]])).to_numpy().T
    for t in ("T", "T0", "T1")
  )
  u = ((x["T"] - x.T0) / (x.T1 - x.T0)).to_numpy()
  levels = dict(linear=np.sqrt((1 - u) * a0**2 + u * a1**2), own=a)
  parts = dict(atm=a, atm0=a0, atm1=a1)
  with np.errstate(divide="ignore", invalid="ignore"):
    parts["at"] = np.log(a / a0) / np.log(a1 / a0)
    for level, v in levels.items():
      got = chords(v, a0, a1, a0 * m0, a1 * m1)
      parts |= {f"{r}_{level}": 100 * (got[r] / m - 1) for r in (BASE, RULE)}
  return x.assign(**parts)[(a0 < a) & (a < a1)]


def skews(x, s, fit=MAIN):
  """`skew_errors` with the expiries' own level: median and mean size, by design
  and maturity. `_curve` is the median that a smooth curve predicts, the
  quadratic of log |b| in log V(0) over the day's expiries, with b = V V'(0)
  (`chords`). All this over `expiries` of the hidden ones, without those that
  are left out, `without`."""
  curve = {}
  for key, t in skewed(s, fit)[lambda t: t.slope < 0].groupby("snapshot"):
    if len(t) > 6:
      a = np.log(t.atm)
      curve[key] = np.polyfit(a, a + np.log(-t.slope), 2)
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "part", "e"])
  every = one.groupby(["design", "maturity"], observed=True)
  one = skew_errors(one[one.snapshot.isin(curve.keys())], s, fit)
  c = np.array([curve[key] for key in one.snapshot]).reshape(-1, 3).T

  def smooth(a):
    return -np.exp(np.polyval(c, np.log(a)))

  a, a0, a1 = one[["atm", "atm0", "atm1"]].to_numpy().T
  told = chords(a, a0, a1, smooth(a0), smooth(a1))
  parts = {}
  for r in (BASE, RULE):
    parts[r] = one[f"{r}_own"]
    parts[f"{r}_curve"] = 100 * (told[r] * a / smooth(a) - 1)
  g = one.assign(**parts).groupby(["design", "maturity"], observed=True)
  size = g[[BASE, RULE]].agg(lambda e: e.abs().mean()).add_suffix("_size")
  out = g[list(parts)].median().join(size).assign(expiries=g.size())
  size = every.size()
  out = out.reindex(size.index).fillna(dict(expiries=0))
  out = out.assign(without=size - out.expiries)
  return out.astype(dict(expiries=int, without=int))


def off_line(a, b):
  """Root mean square distance of the points (a, b) from a straight line, in
  percent of that of b from zero."""
  miss = b - np.polyval(np.polyfit(a, b, 1), a)
  return 100 * np.sqrt((miss**2).mean() / (b**2).mean())


def lines(s, fit=MAIN):
  """How far b = V(0) V'(0) is from a straight line in V(0), where RULE finds
  the skew, and in V(0)^2, where BASE does (`chords`), across the expiries of
  a day, by maturity and with at least four of them: medians of `off_line`
  over days, and the share of days on which the first line is `closer`."""
  s = s[s.fit == fit]
  far = s[s["T"] * 365 > SHORT].assign(maturity="beyond 14d")
  by, rows = ["underlying", "maturity", "day"], {}
  for t in (s, far):
    for key, q in t.groupby(by, observed=True):
      if len(q) > 3:
        b = q.atm * q.slope
        rows[key] = off_line(q.atm, b), off_line(q.atm**2, b)
  at = pd.MultiIndex.from_tuples(rows, names=by)  # empty on short chains
  d = pd.DataFrame(rows.values(), at, [RULE, BASE])
  g = d.assign(closer=d[RULE] < d[BASE]).groupby(by[:2], sort=False)
  return g[[RULE, BASE]].median().assign(closer=g.closer.mean(), days=g.size())


def coverage(x, f):
  """Days and fits behind each design: attempted, failed and why."""
  g = f.groupby(["fit", "design"])
  out = g.agg(snapshots=("snapshot", "nunique"), ok=("ok", "sum"))
  out["failed"] = g.size() - out.ok
  x = x.assign(design=x.part)
  scored = x.groupby(["fit", "design"], observed=True)
  out["days"] = scored.day.nunique()
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "fit", "design", "e"])
  cut = one.groupby(["fit", "design"]).cut
  out["expiries"], out["cut_share"] = cut.size(), cut.mean()
  return out


def main(results, datasets, dest=None, tex=None):
  """Write the report on the runs `datasets` into the directory dest, and the
  rows of the paper's tables (rules_tex.py) into the directory tex."""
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
    f"of blocks of {WEEKS} weeks.\n",
  ]

  tabs = {}

  def put(title, tab, name, index=True):
    tabs[name] = tab
    tab.to_csv(dest / f"{name}.csv", index=index)
    md.extend([f"## {title}\n", fmt(tab), "\n"])

  def each(make, names=("data",), among=None):
    parts = {ds: make(ds, *data[ds]) for ds in among or data}
    return pd.concat(parts, names=list(names))

  def main_rows(x, fit=MAIN):
    return x[x.fit == fit]

  for fit in (MAIN, SECOND):
    tab = each(lambda ds, x, g, f, s, fit=fit: table(main_rows(x, fit)))
    put(f"Error at held-out expiries, {fit}", tab, f"accuracy_{fit}")
  by = ("design", "maturity")
  tab = each(
    lambda ds, x, g, f, s: by_level(lambda v: table(main_rows(x), v, by))
  )
  put("Error by maturity and level", tab, "maturity")
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x)))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}", tab, "paired", False)
  lose = tab[tab.lo95 > 0].reset_index(drop=True)
  put(f"Where {RULE} is worse than {BASE}", lose, "losses", False)
  others = [r for r in ORDER if r not in (RULE, BASE)]
  tab = each(
    lambda ds, x, g, f, s: paired(
      main_rows(x), [r for r in others if (x.rule == r).any()], parts=overall
    )
  )
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus the other rules", tab, "paired_others", False)
  tab = each(lambda ds, x, g, f, s: table(main_rows(x), "own"))
  put("Error with the held-out expiry's own level (shape)", tab, "shape")
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x), value="own"))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}, own level", tab, "paired_shape", False)
  tab = each(lambda ds, x, g, f, s: far_errors(main_rows(x)))
  put("Error beyond 14 days, by level", tab, "far")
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
  tab = each(lambda ds, x, g, f, s: checks(g), ("data", "fits"))
  put("Conditions of the theorem and arbitrage", tab, "gaps")
  tab = each(lambda ds, x, g, f, s: coverage(x, f))
  put("Days, fits and held-out expiries", tab, "coverage")
  sample = {
    ds: dict(
      days=main_rows(x).day.nunique(),
      expiries=main_rows(s).groupby("snapshot").size().mean(),
    )
    for ds, (x, _, _, s) in data.items()
  }
  tab = pd.DataFrame(sample).T.rename_axis("data")
  put("Days, and expiries of a day before any is hidden", tab, "sample")
  bad = each(lambda ds, x, g, f, s: f[~f.ok])
  cols = ["day", "underlying", "design", "fit", "error"]
  put(
    "Failed fits",
    bad.reset_index("data")[["data", *cols]].reset_index(drop=True),
    "failed",
    False,
  )
  tab = each(lambda ds, x, g, f, s: unpriced(x))
  if len(tab):
    put("Hidden expiries without a price, by level", tab, "unpriced")
  tab = each(
    lambda ds, x, g, f, s: pd.concat(
      {fit: levels(main_rows(x, fit)) for fit in x.fit.unique()},
      names=["fit"],
    )
  )
  put(f"{RULE} and {BASE} beyond 14 days, by level", tab, "levels")
  units = [ds for ds, (x, *_) in data.items() if "vol_err" in x]
  if units:
    tab = each(lambda ds, x, g, f, s: levels(main_rows(x), "vol_"), among=units)
    put("The same in points of volatility", tab, "levels_points")
    tab = each(lambda ds, x, g, f, s: levels(main_rows(x), "in_"), among=units)
    tab = tab[[BASE, RULE, "diff", "lo95", "hi95", "days", "weeks"]]
    put("The same, share of the quotes inside the spread", tab, "levels_inside")
  tab = each(lambda ds, x, g, f, s: against(main_rows(x)))
  put(f"{RULE} against every rule, by level", tab, "against")
  mids = [ds for ds, (x, *_) in data.items() if "mid_err" in x]
  if mids:
    tab = each(lambda ds, x, g, f, s: against(main_rows(x), "mid_"), among=mids)
    put("The same, distance to the mid in half-spreads", tab, "against_mid")
  tab = each(lambda ds, x, g, f, s: every_rule(main_rows(x), g))
  put("Every rule by level: errors, negative densities", tab, "rules")
  pairs = {ds: g for ds, (_, g, *_) in data.items() if f"g_{BASE}" in g}
  if pairs:
    parts = {
      (ds, *key): densities(t)
      for ds, g in pairs.items()
      for key, t in g.groupby(["fit", "design"])
    }
    tab = pd.concat(parts).rename_axis(["data", "fit", "design", "rule"])
    put("Pairs with a negative density at some weight", tab, "densities")
    tab = pd.concat(
      {ds: distinct(g) for ds, g in pairs.items()}, names=["data"]
    )
    put("Distinct pairs of expiries with a violation", tab, "distinct")
    pairs["all"] = pd.concat(pairs.values())
    put("The same, all data together", densities(pairs["all"]), "densities_all")
    tab = distinct(pairs["all"])
    put("Distinct pairs, all data together", tab, "distinct_all")
    tab = {fit: distinct(g) for fit, g in pairs["all"].groupby("fit")}
    tab = pd.concat(tab, names=["fit"])
    put("Distinct pairs by fit, all data together", tab, "distinct_fit")
    tab = pd.concat(
      {ds: surfaces(g) for ds, g in pairs.items() if ds != "all"},
      names=["data"],
    )
    put("Share of the days with a violation", tab, "surfaces")
    tab = pd.concat({ds: reach(g) for ds, g in pairs.items()}, names=["data"])
    put("Largest V^2 - k V V'", tab, "reach")
  tab = each(lambda ds, x, g, f, s: lines(s))
  put(
    "Which straight line the skew follows, residuals in percent", tab, "lines"
  )
  tab = each(lambda ds, x, g, f, s: robust(x))
  put("Beyond 14 days, with other choices", tab, "robust")
  tab = each(
    lambda ds, x, g, f, s: pd.DataFrame(
      {
        key: gains(t)
        for key, t in main_rows(x[x.beyond]).groupby(["design", "region"])
      }
    ).T.rename_axis(["design", "region"])
  )
  put("Beyond 14 days, by region of strikes", tab, "region_far")
  local = {
    ds: load_local(results, ds).loc[lambda v: v.fit == MAIN]
    for ds in data
    if (results / f"rules-local-{ds}.parquet").exists()
  }
  if local:
    tab = each(lambda ds, *_: levels(sizes(local[ds])), among=local)
    put("Error of the local volatility, in points", tab, "local")
    tab = each(lambda ds, *_: far_errors(sizes(local[ds])), among=local)
    put("The same, every rule", tab, "local_rules")
    by = ("design", "z")
    tab = each(
      lambda ds, *_: by_level(lambda v: table(local[ds], v, by)), among=local
    )
    put("The same with its sign, by strike", tab, "local_signed")
  money = {ds: results / f"rules-money-{ds}.parquet" for ds in data}
  money = {
    ds: summary(pd.read_parquet(path))
    for ds, path in money.items()
    if path.exists()
  }
  if money:
    tab = pd.concat(money, names=["data"])
    put("What the choice of the rule is worth, in points", tab, "money")
  (dest / "RULES.md").write_text("\n".join(md))
  print(f"wrote {dest}")
  if tex:
    from .rules_tex import write  # it needs the names above

    write(tabs, tex)
    print(f"wrote {tex}")
