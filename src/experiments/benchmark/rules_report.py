"""Tables and claims of the comparison of the rules between expiries.

Reads the runs results/rules-DATASET (rules_run.py) and writes one CSV per
table and RULES.md, never into the repository. A claim is a comparison with a
pass rule, and `claims`, `second`, `third` and `fourth` evaluate four sets of
them. DATASET:calendar takes the rows in calendar time only. The tables on
local volatilities and on products need the runs
results/rules-local-DATASET.parquet and results/rules-money-DATASET.parquet
(rules_money.py), and a table for which a run has no columns is left out. The
tables have the smiles of the main fit (rules_run.MAIN), if they do not say
otherwise, and those whose names end with that of SECOND repeat a table with
the second one.

The error of a rule on one day is its mean over the held-out quotes of that
day, the coins of one date together, and a table averages it over days. A
paired difference is the mean over days of the daily differences. Intervals
are 95% percentile intervals over BOOT resamples of blocks of WEEKS whole ISO
weeks, each drawn from its own numpy default_rng(SEED). Those of the claims
draw single weeks.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .report import fmt
from .rules import RULES
from .rules_money import summary
from .rules_run import INDEXES, MAIN, SECOND, TABLES

RULE, BASE = "rays", "strike"
ORDER = [*RULES]
DESIGNS = ["one-out", "monthlies", "cycle", "thin-0.4", "thin-0.8"]
# The other rules that never give arbitrage between free smiles.
FREE = ("rays-variance", "normal", "quantiles", "greater")
BOOT, SEED = 10_000, 0
# Weeks that the resamples draw together. The differences between two rules in
# neighboring weeks have correlations of about 0.6, so single weeks give
# standard errors that are too small. The claims still take them.
WEEKS, CLAIM_WEEKS = 4, 1
# Pass rules of the claims.
GAIN = 0.10  # (a) thinned chains, beyond SHORT: this share below BASE
TIE = 0.005  # (b) full chain: half-spreads from BASE
CLOCK = 0.5  # (d) full SPX chain: trading over calendar time
SHORT = 14.01  # days; 14 days and a rounding margin
SIZES = (1e-9, 1e-3, 1e-2)  # of the violations that `distinct` counts
EVEN = 1.5  # exponent of the skew below which RULE beats BASE (`exponents`)
FLAT = 0.01  # a smaller skew, relative to the median size, counts as zero
# The markets of `fourth`, and the day from which on its claims have to hold
# as well.
NEW, SINCE = ("NDX", "RUT"), "20250701"
# The columns of the errors by at-the-money level (rules_run.score).
LEVELS = {"linear": "err", "power": "power", "own": "own"}
# The level at the money of the main tables, one of LEVELS, and that of the
# usual rule in them. This is the only place that sets it: with "own" every rule
# has the hidden expiry's own level, so no clock enters, and the usual rule is
# BASE. `levels` compares all three.
LEVEL = "power"
USUAL = "own" if LEVEL == "own" else "linear"
VALUE, USUAL_VALUE = LEVELS[LEVEL], LEVELS[USUAL]
NAMES = {
  "linear": "linear in time",
  "power": "a power of time",
  "own": "the hidden expiry's own",
}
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
  the rule `white` that rules_log.py has found, if its file `path` exists. The
  search of rules.densities misses some of those next to a strike where two
  smiles meet."""
  if not Path(path).exists():
    return g
  at = ["snapshot", "symbol", "announcement", "window", "day", "clock"]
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


def main_clock(x):
  return "trading" if (x.clock == "trading").any() else "calendar"


def is_index(x):
  return x.underlying.isin(INDEXES).all()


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


def main_table(x, by=("design",)):
  """`table` with the level of the main tables, and `usual`, which is BASE with
  the level USUAL."""
  return table(x, VALUE, by).assign(usual=table(x, USUAL_VALUE, by)[BASE])


def far_errors(x):
  """Errors beyond SHORT with the level of the main tables. `usual` is BASE with
  the level USUAL; the columns after it compare RULE with it."""
  x = x[x.beyond]
  c = {
    design: compare(g, value=VALUE, against=USUAL_VALUE)
    for design, g in x.groupby("design", observed=True)
  }
  keep = ["change", "change_lo95", "change_hi95", "better"]
  out = main_table(x)
  return out.join(pd.DataFrame(c).T[keep])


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
  `block` weeks each. Without such a day all is nan, and no claim passes."""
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


def compare(x, rule=RULE, base=BASE, value="err", against=None, block=WEEKS):
  """`versus` for two rules on the rows x, both with the level `value`, or the
  second one with the level `against`."""
  d = daily(x, value)
  e = daily(x, against) if against else d
  a, b = (q.reindex(columns=[r])[r] for q, r in ((d, rule), (e, base)))
  return versus(a, b, block)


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
  """RULE against BASE beyond SHORT by design, both with the same level at the
  money, for each of LEVELS, and RULE with the power of the clock against BASE
  with the linear level (`usual`). unit: "" for half-spreads, "vol_" for
  points of volatility, "in_" for the share of the quotes whose spread
  contains the price."""
  pairs = {level: (c, c) for level, c in LEVELS.items()}
  pairs["usual"] = "power", "err"
  rows = {
    (design, level): compare(g, value=unit + a, against=unit + b)
    for design, g in x[x.beyond].groupby("design", observed=True)
    for level, (a, b) in pairs.items()
  }
  at = pd.MultiIndex.from_tuples(rows, names=["design", "level"])
  return pd.DataFrame(rows.values(), at)


def against(x, unit="", level=LEVEL):
  """RULE against the usual rule (`usual`, BASE with the level USUAL) and
  against every other rule, by design, beyond and within SHORT. All
  but the usual rule have the same `level` of LEVELS. unit as in `levels`, or
  "mid_" for the distance to the mid in half-spreads."""
  rows = {}
  for (design, far), g in x.groupby(["design", "beyond"], observed=True):
    errors = daily(g, unit + LEVELS[level])
    others = {"usual": daily(g, unit + USUAL_VALUE)[BASE]}
    others |= {r: errors[r] for r in errors if r != RULE}
    for name, e in others.items():
      at = design, "beyond 14d" if far else "within 14d", name
      rows[at] = versus(errors[RULE], e.rename("base"))
  names = pd.MultiIndex.from_tuples(rows, names=["design", "span", "against"])
  return pd.DataFrame(rows.values(), names)


def gains(x, block=WEEKS):
  """RULE with the level of the main tables (`rays`), against the usual rule
  (`usual`: `change`, `better`) and against BASE with the same level (`strike`:
  `same`, `same_better`)."""
  a = compare(x, value=VALUE, against=USUAL_VALUE, block=block)
  b = compare(x, value=VALUE, block=block)
  out = dict(usual=a[BASE], strike=b[BASE], rays=a[RULE])
  for name, better, c in (("change", "better", a), ("same", "same_better", b)):
    ends = {f"{name}_{end}": c[f"change_{end}"] for end in ("lo95", "hi95")}
    out |= {name: c["change"], **ends, better: c["better"]}
  return out | dict(days=a["days"], blocks=a["weeks"])


def one_each(x):
  """The rows x with every held-out expiry, not every quote, counting once."""
  at = ["snapshot", "clock", "fit", "part", "e", "rule"]
  n = x.groupby(at).n.transform("sum")
  return x.assign(**{c: x[c] / n for c in ("n", *LEVELS.values())})


def robust(x, clock):
  """`gains` beyond SHORT by design: as in the other tables, and with one
  choice changed at a time. x has all fits and clocks."""
  x = x[x.beyond]
  at, fit = x.clock == clock, x.fit
  main = x[at & (fit == MAIN)]
  cases = {
    "as scored": (main, WEEKS),
    "one weight per expiry": (one_each(main), WEEKS),
    "single weeks": (main, 1),
    "blocks of 13 weeks": (main, 13),
    "second fit": (x[at & (fit == SECOND)], WEEKS),
    "no fit": (x[at & (fit == "none")], WEEKS),
    "other clock": (x[~at & (fit == MAIN)], WEEKS),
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

  parts = {
    f"{fit}, {clock} time": one(x)
    for (fit, clock), x in g.groupby(["fit", "clock"])
  }
  return pd.DataFrame(parts).T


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
  repeats: two expiries of one snapshot count once, whatever the fits, clocks
  and designs in which they are neighbors.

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


def surfaces(g, by=("clock", "fit", "design")):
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
  cols, by = [*LEVELS.values()], ["clock", "fit", "design", "rule"]
  x = x[x[cols].isna().any(axis=1)]
  each = x[cols].isna().groupby([x[c] for c in (*by, "snapshot", "e")])
  return each.any().groupby(by).sum()


def every_rule(x, g):
  """One row a rule: its errors beyond SHORT by design, with the level of the
  main tables, after `usual`, BASE with the level USUAL; the hidden expiries
  behind them that are `unpriced`; and its `densities` over the pairs g. The
  usual rule's are those of BASE."""
  far = far_errors(x)
  out = far[["usual", *(r for r in ORDER if r in far)]].T
  out = out[[d for d in DESIGNS if d in out]].rename_axis("rule")
  lost = unpriced(x[x.beyond])[VALUE].groupby("rule").sum()
  out["unpriced"] = lost.reindex(out.index, fill_value=0)
  bad = densities(g)
  if len(bad):
    out = out.join(pd.concat([bad.loc[[BASE]].rename({BASE: "usual"}), bad]))
  return out


def clocks(x, value="err", block=WEEKS, fit=MAIN):
  """RULE on the full chain under both clocks, on the days with both."""
  x = x[(x.design == "one-out") & (x.fit == fit) & (x.rule == RULE)]
  x = x.assign(rule=x.clock.map({"trading": RULE, "calendar": BASE}))
  c = compare(x, value=value, block=block)
  return {
    {RULE: "trading", BASE: "calendar"}.get(k, k): v for k, v in c.items()
  }


def scored(x, **level):
  """`compare` for a claim."""
  return compare(x, block=CLAIM_WEEKS, **level)


def line(claim, on, c, rule, ok):
  """One claim: where, the comparison behind it, its pass rule, the outcome."""
  keep = ("diff", "lo95", "hi95", "change", "days", "better", "weeks")
  c = {k: c.get(k) for k in (RULE, BASE, *keep)}
  return dict(claim=claim, on=on, **c, pass_rule=rule, passed=bool(ok))


def gain(claim, main, index, **level):
  """On thinned chains, beyond SHORT: RULE is GAIN better than BASE."""
  # Chains that trade around the clock are spaced by about 0.3 as they are.
  for design in ("thin-0.4", "thin-0.8") if index else ("thin-0.8",):
    c = scored(main[(main.design == design) & main.beyond], **level)
    ok = c["change"] <= -GAIN and c["hi95"] < 0
    rule = f"change <= -{GAIN:.0%} and hi95 < 0"
    yield line(claim, f"{design}, beyond 14 days", c, rule, ok)


def safe(claim, g):
  """The condition of the theorem holds in every gap, and no average along rays
  has arbitrage that the two smiles do not have, both between the quotes of the
  two smiles (`checks`)."""
  t = checks(g)
  bad = t[["conditions_fail", "negative_density"]]
  on = f"{int(t.gaps.sum())} gaps, {int(bad.sum().sum())} failures"
  return line(claim, on, {}, "none", not bad.any(axis=None))


def claims(x, g, fit=MAIN):
  """The primary claims (a) to (d) on one data set, with their outcome."""
  index = is_index(x)
  main = x[(x.clock == main_clock(x)) & (x.fit == fit)]
  rows = list(gain("a", main, index))
  c = scored(main[main.design == "one-out"])
  ok = abs(c["diff"]) <= TIE if index else c["diff"] <= TIE
  rule = f"|diff| <= {TIE}" if index else f"diff <= {TIE}"
  rows.append(line("b", "full chain", c, rule, ok))
  rows.append(safe("c", g[g.fit == fit]))
  if index:
    c = clocks(x, block=CLAIM_WEEKS, fit=fit)
    ok = c["trading"] <= CLOCK * c["calendar"]
    c = {RULE: c["trading"], BASE: c["calendar"], **c}
    rule = f"trading <= {CLOCK} x calendar"
    on = "full chain, trading against calendar time"
    rows.append(line("d", on, c, rule, ok))
  return pd.DataFrame(rows)


def second(x, g, fit=MAIN):
  """The claims (2a) to (2d) of the second round. RULE has the at-the-money
  level that is a power of the clock. BASE has the linear one in (2a) and
  (2c), which is the usual rule, and the same level as RULE in (2b)."""
  index = is_index(x)
  main = x[(x.clock == main_clock(x)) & (x.fit == fit)]
  usual = dict(value="power", against="err")
  rows = [
    *gain("2a", main, index, **usual),
    *gain("2b", main, index, value="power"),
  ]
  full, on = main[main.design == "one-out"], "full chain"
  if not index:
    full, on = full[full.beyond], "full chain, beyond 14 days"
  c = scored(full, **usual)
  rows.append(line("2c", on, c, f"diff <= {TIE}", c["diff"] <= TIE))
  rows.append(safe("2d", g[g.fit == fit]))
  return pd.DataFrame(rows)


def third(x, g, fit=MAIN):
  """The claims (3a) to (3d) of the third round, on one coin, with the levels
  of the second one and all maturities: the clock with slower weekends beats
  the calendar within SHORT, and on that clock RULE beats the usual rule and
  BASE at the same level, on the full chain and on the thinnest one."""
  main = x[(x.clock == "trading") & (x.fit == fit)]
  rule = f"change <= -{GAIN:.0%} and hi95 < 0"

  def better(claim, on, c):
    ok = c["change"] <= -GAIN and c["hi95"] < 0
    return line(claim, on, c, rule, ok)

  c = clocks(x[~x.beyond], "power", CLAIM_WEEKS, fit)
  c = {RULE: c["trading"], BASE: c["calendar"], **c}
  on = "full chain, within 14 days, trading against calendar time"
  rows = [better("3a", on, c)]
  for claim, against in (("3b", "err"), ("3c", "power")):
    for design, on in (("one-out", "full chain"), ("thin-0.8", "thin-0.8")):
      c = scored(main[main.design == design], value="power", against=against)
      rows.append(better(claim, on, c))
  rows.append(safe("3d", g[g.fit == fit]))
  return pd.DataFrame(rows)


def fourth(x, g, v, fit=MAIN):
  """The claims (4a) to (4e) of the fourth round, on one index: those of the
  second one, (4b) also with the hidden expiry's own level, and that RULE is
  closer than the usual rule to the local volatility of the full chain, on
  the rows v of rules_money.local."""
  main = x[(x.clock == main_clock(x)) & (x.fit == fit)]
  usual = dict(value="power", against="err")
  rows = list(gain("4a", main, True, **usual))
  for value, name in (("power", "new level"), ("own", "own level")):
    for row in gain("4b", main, True, value=value):
      rows.append(dict(row, on=f"{row['on']}, {name}"))
  c = scored(main[main.design == "one-out"], **usual)
  rows.append(line("4c", "full chain", c, f"diff <= {TIE}", c["diff"] <= TIE))
  rows.append(safe("4d", g[g.fit == fit]))
  rows += gain("4e", v[v.fit == fit], True, **usual)
  return pd.DataFrame(rows)


def level_errors(x):
  """Error of the at-the-money volatility of the held-out expiries, in
  percent, under the two levels: mean, mean size and share above the
  market's, over expiries."""
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "part", "e"])
  parts = {}
  for name, col in (("linear", "level"), ("power", "power_level")):
    e = 50 * np.log(one[col] / one.own_level)
    parts |= {f"{name}_mean": e, f"{name}_size": e.abs(), f"{name}_high": e > 0}
  g = one.assign(**parts).groupby(["design", "maturity"], observed=True)
  return g[list(parts)].mean().assign(expiries=g.size())


def skewed(s, fit=MAIN):
  """The smiles s of a fit in the main clock, without those whose skew V'(0) is
  practically zero: less than FLAT times its median size over all of them. An
  error relative to such a skew says nothing, and neither does its logarithm."""
  s = s[(s.clock == main_clock(s)) & (s.fit == fit)]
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
  a skew (`skewed`). At the money and for a narrow gap, RULE has the smaller
  error in the slope of the smile if g < EVEN, and BASE if g > EVEN."""
  s = skewed(s, fit)
  by = ["underlying", "maturity", "day"]
  d = s.groupby(by, observed=True)[["atm", "slope"]].apply(exponent)
  d = d.dropna().rename("g").reset_index()
  rows = {}
  for key, t in d.groupby(by[:2], observed=True):
    b = bootstrap(t.g, 0 * t.g, blocks(t.day, WEEKS))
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


def skews(x, s, fit=MAIN):
  """Error of the skew V'(0) at the held-out expiries, in percent, with
  their own level: median and mean size, by design and maturity. The smiles
  come from the fit to every expiry. `_curve` is the median that a smooth
  curve predicts, the quadratic of log |b| in log V(0) over the day's
  expiries, with b = V V'(0) (`chords`).

  All this over `expiries` of the hidden ones. The others, `without`, are left
  out because their own skew or that of a neighbor is not negative or is
  practically zero (`skewed`), or because V(0) is not between those of the
  neighbors."""
  s = skewed(s, fit)
  s = s[s.slope < 0]
  curve = {}
  for key, t in s.groupby("snapshot"):
    if len(t) > 6:
      a = np.log(t.atm)
      curve[key] = np.polyfit(a, a + np.log(-t.slope), 2)
  one = x[x.rule == RULE].drop_duplicates(["snapshot", "part", "e"])
  every = one.groupby(["design", "maturity"], observed=True)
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
  s = s[(s.clock == main_clock(s)) & (s.fit == fit)]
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
  f = f.assign(tied=f.error == "two expiries at one time")
  g = f.groupby(["clock", "fit", "design"])
  out = g.agg(
    snapshots=("snapshot", "nunique"), tied=("tied", "sum"), ok=("ok", "sum")
  )
  out["failed"] = g.size() - out.tied - out.ok
  x = x.assign(design=x.part)
  scored = x.groupby(["clock", "fit", "design"], observed=True)
  out["days"] = scored.day.nunique()
  one = x[x.rule == RULE].drop_duplicates(
    ["snapshot", "clock", "fit", "design", "e"]
  )
  cut = one.groupby(["clock", "fit", "design"]).cut
  out["expiries"], out["cut_share"] = cut.size(), cut.mean()
  return out


def main(results, datasets, dest=None, tex=None):
  """Write the report on the runs `datasets` into the directory dest, and the
  rows of the paper's tables (rules_tex.py) into the directory tex."""
  from . import fallback  # it needs the names above

  results = Path(results)
  dest = Path(dest) if dest else results / "rules-report"
  dest.mkdir(parents=True, exist_ok=True)
  runs, data = {}, {}
  for ds in datasets:
    name, _, clock = ds.partition(":")
    if name not in runs:
      runs[name] = load(results, name)
    data[ds] = runs[name]
    if clock:
      data[ds] = [t[t.clock == clock] for t in runs[name]]
  md = [
    "# Rules between expiries (`python -m experiments.benchmark "
    "rules-report`)\n",
    "Errors: distance outside the spread in half-spreads, mean over the "
    "held-out quotes of a day, then over days. Differences: "
    f"`{RULE}` minus the other rule, 95% intervals over {BOOT} resamples "
    f"of blocks of {WEEKS} weeks, and of single weeks for the claims.\n",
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
    return x[(x.clock == main_clock(x)) & (x.fit == fit)]

  tab = each(lambda ds, x, g, f, s: claims(x, g)).reset_index("data")
  put("Primary claims", tab.reset_index(drop=True), "claims", False)
  tab = each(lambda ds, x, g, f, s: second(x, g)).reset_index("data")
  put("Claims of the second round", tab.reset_index(drop=True), "second", False)
  coins = [
    ds
    for ds, (x, *_) in data.items()
    if main_clock(x) == "trading" and not is_index(x)
  ]
  for fit, name in ((MAIN, "third"), (SECOND, f"third_{SECOND}")):
    if coins:
      tab = [third(*data[ds][:2], fit).assign(data=ds) for ds in coins]
      put(f"Claims of the third round, {fit}", pd.concat(tab), name, False)
  new = [ds for ds, (x, *_) in data.items() if x.underlying.isin(NEW).all()]
  for fit, name in ((MAIN, "fourth"), (SECOND, f"fourth_{SECOND}")):
    tab = []
    for ds in new:
      parts = *data[ds][:2], sizes(load_local(results, ds))
      for since in ("", SINCE):
        c = fourth(*(t[t.day >= since] for t in parts), fit)
        tab.append(c.assign(data=ds, since=since))
    if new:
      put(f"Claims of the fourth round, {fit}", pd.concat(tab), name, False)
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
  for fit in (MAIN, SECOND):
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
  level = f"the level {NAMES[LEVEL]}"
  tab = each(lambda ds, x, g, f, s: main_table(main_rows(x)))
  put(f"Error, {level}", tab, "main")
  by = ("design", "maturity")
  tab = each(lambda ds, x, g, f, s: main_table(main_rows(x), by))
  put(f"Error by maturity, {level}", tab, "main_maturity")
  far = each(lambda ds, x, g, f, s: far_errors(main_rows(x)))
  put(f"Error beyond 14 days, {level}", far, "main_far")
  tab = each(lambda ds, x, g, f, s: paired(main_rows(x), value=VALUE))
  tab = tab.reset_index("data").reset_index(drop=True)
  put(f"{RULE} minus {BASE}, both that level", tab, "paired_main", False)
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
  for make, name in ((claims, "claims"), (second, "second")):
    tab = each(lambda ds, x, g, f, s, make=make: make(x, g, SECOND))
    tab = tab.reset_index("data").reset_index(drop=True)
    title = f"The table {name} with the second fit, {SECOND}"
    put(title, tab, f"{name}_{SECOND}", False)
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
  tab = each(lambda ds, x, g, f, s: unpriced(x))
  if len(tab):
    put("Hidden expiries without a price, by level", tab, "unpriced")
  tab = each(
    lambda ds, x, g, f, s: pd.concat(
      {fit: levels(main_rows(x, fit)) for fit in x.fit.unique()},
      names=["fit"],
    )
  )
  put("Level and coordinate, beyond 14 days", tab, "levels")
  units = [ds for ds, (x, *_) in data.items() if "vol_err" in x]
  if units:
    tab = each(lambda ds, x, g, f, s: levels(main_rows(x), "vol_"), among=units)
    put("The same in points of volatility", tab, "levels_points")
    tab = each(lambda ds, x, g, f, s: levels(main_rows(x), "in_"), among=units)
    tab = tab[[BASE, RULE, "diff", "lo95", "hi95", "days", "weeks"]]
    put("The same, share of the quotes inside the spread", tab, "levels_inside")
  tab = each(lambda ds, x, g, f, s: against(main_rows(x)))
  put(f"{RULE} against every rule, {level}", tab, "against")
  for at, name in NAMES.items():
    if at != LEVEL:
      tab = each(lambda ds, x, g, f, s, at=at: against(main_rows(x), level=at))
      put(f"The same, the level {name}", tab, f"against_{at}")
  mids = [ds for ds, (x, *_) in data.items() if "mid_err" in x]
  if mids:
    tab = each(lambda ds, x, g, f, s: against(main_rows(x), "mid_"), among=mids)
    put("The same, distance to the mid in half-spreads", tab, "against_mid")
  tab = each(lambda ds, x, g, f, s: every_rule(main_rows(x), g))
  put("Every rule: errors beyond 14 days, negative densities", tab, "rules")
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
    # Two data sets can share fits, those of one run in calendar time.
    one = ["snapshot", "clock", "fit", "design", "T0"]
    pairs["all"] = pd.concat(pairs.values()).drop_duplicates(one)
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
    if all(f"growth_{fallback.TEST}" in g for g in pairs.values()):
      tab = each(
        lambda ds, x, g, f, s: pd.concat(
          {fit: fallback.table(main_rows(x, fit), g) for fit in g.fit.unique()},
          names=["fit"],
        )
      )
      put(f"White's rule with a test, {level}", tab, "tested")
      at = ["clock", "fit", "design"]
      tab = each(lambda ds, x, g, f, s: fallback.days(g, at))
      put("How often it fails, and changes overnight", tab, "tested_days")
    tab = pd.concat({ds: reach(g) for ds, g in pairs.items()}, names=["data"])
    put("Largest V^2 - k V V'", tab, "reach")
  tab = each(lambda ds, x, g, f, s: lines(s))
  put(
    "Which straight line the skew follows, residuals in percent", tab, "lines"
  )
  tab = each(
    lambda ds, x, g, f, s: robust(runs[ds.partition(":")[0]][0], main_clock(x))
  )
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
    put(f"The same, every rule, {level}", tab, "local_rules")
    by = ("design", "z")
    tab = each(lambda ds, *_: main_table(local[ds], by), among=local)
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
