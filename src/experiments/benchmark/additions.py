"""The tables of the section "Additions after a review" of the protocol
(docs/paper/protocol.md), in Markdown.

    python -m experiments.benchmark.additions [RESULTS]

It reads what `bench rules-report`, `stocks report` and `rules_log report` have
written into RESULTS/rules-report, RESULTS/stocks and RESULTS/rules-log (the
last one may be missing), by default those of the data directory, and computes
no error itself. A change is that of the error from
the other rule to rays, with its 95% interval. A table that does not name its
fit has the main one (rules_run.MAIN). That is CVI now, and was LSCW when the
section was written: its numbers are those of the tags that it names."""

import sys
from pathlib import Path

import pandas as pd

from .. import DATA
from .rules_report import BASE, FREE, LEVELS, RULE, SIZES
from .rules_run import MAIN, SECOND

MINUS, DASH = "\u2212", "\u2013"
FAR, NEAR = "beyond 14d", "within 14d"
WINDOWS = {"before": "before results", "ordinary": "ordinary days"}
# The rules whose local volatility is compared.
LOCAL = ("usual", BASE, "shape", "white", "normal", RULE)
PLACES = "any", "inner"
PARTS = {
  ("density", "everywhere"): "density",
  ("density", "inner"): "density, inside the quotes",
  ("growth", "everywhere"): "calendar",
  ("growth", "inner"): "calendar, inside the quotes",
}


def percent(x):
  if pd.isna(x):
    return DASH
  text = f"{100 * x:+.0f}%"
  return "0%" if text[1:] == "0%" else text.replace("-", MINUS)


def change(r):
  """The change in a row of a comparison, and its interval."""
  ends = (percent(r[f"change_{end}"]) for end in ("lo95", "hi95"))
  return f"{percent(r.change)} [{', '.join(ends)}]"


def pair(tab, at):
  """The error of the other rule, that of rays and the change in the row `at`
  of a comparison, or dashes if there is no such row."""
  if at not in tab.index:
    return [DASH] * 3
  r = tab.loc[at]
  return [f"{r.base:.3f}", f"{r[RULE]:.3f}", change(r)]


def markdown(title, head, rows):
  """rows: lists of cells."""
  lines = (" | ".join(x) for x in (head, ["---"] * len(head), *rows))
  return "\n".join([f"**{title}**", "", *(f"| {x} |" for x in lines), ""])


def chains(tab):
  """The data sets and chains of a comparison, with the first two cells."""
  for data, chain in tab.index.droplevel(["span", "against"]).unique():
    yield (data, chain), [f"`{data}`", chain]


def one_rule(rule, power, linear, own):
  """Rays against a rule: with the power of time beyond and within two weeks,
  and beyond them with the other levels."""
  parts = (power, FAR), (power, NEAR), (linear, FAR), (own, FAR)
  parts = [(tab.sort_index(), span) for tab, span in parts]
  for at, start in chains(power):
    found = (pair(tab, (*at, span, rule)) for tab, span in parts)
    yield start + [cell for part in found for cell in part]


def mid(tab, spread):
  """The errors of five rules by the distance to the mid beyond two weeks, and
  the change along rays by it and by the distance outside the spread."""
  sets = [x.sort_index() for x in (tab, spread)]
  for at, start in chains(tab):
    far, out = (x.loc[(*at, FAR)] for x in sets)
    errors = [*far.base[["usual", BASE, "shape", "white"]], far.loc[BASE, RULE]]
    changes = (
      cell
      for other in ("usual", BASE)
      for cell in (change(far.loc[other]), percent(out.change[other]))
    )
    yield [*start, *(f"{x:.3f}" for x in errors), *changes]


def violations(tab):
  """The rows of rules_report.distinct with a violation: pairs of smiles,
  distinct pairs of expiries by the size of the violation, and the least
  value."""
  sizes = [f"below {size:g}" for size in SIZES]
  for at, r in tab.iterrows():
    *start, rule, what, where = at
    if (what, where) in PARTS and r["rows"]:
      counts = (f"{int(r[c]):,}" for c in ("rows", *sizes, "of"))
      least = f"{r.least:.2g}".replace("-", MINUS)
      start = [f"`{x}`" for x in (*start, rule)]
      yield [*start, PARTS[what, where], *counts, least]


def free(tab):
  """The error of rays beyond two weeks, then that of each rule of FREE and
  the change from it to rays."""
  tab = tab.sort_index()
  for at, start in chains(tab):
    found = [pair(tab, (*at, FAR, rule)) for rule in FREE]
    rays = f"{tab.loc[(*at, FAR, BASE), RULE]:.3f}"
    yield [*start, rays, *(x for error, _, c in found for x in (error, c))]


def local(tab, names):
  """The errors of the local volatility by rule, with the level a power of
  time, and the change from the usual rule to rays: on the indexes and coins
  (rules_report.far_errors), then on the single stocks (stocks.others and
  stocks.levels)."""
  for (data, chain), r in tab.iterrows():
    errors = (f"{r[rule]:.2f}" for rule in LOCAL)
    yield [f"`{data}`", chain, *errors, change(r)]
  at = MAIN, "monthly"
  rules, levels = (x.xs(at, level=("fit", "design")) for x in names)
  for window, name in WINDOWS.items():
    if ("usual", window) in levels.index:
      usual = levels.loc[("usual", window)]
      r = {**rules.loc[window].base, "usual": usual.base, RULE: usual[RULE]}
      errors = (f"{r[rule]:.2f}" for rule in LOCAL)
      yield ["stocks", f"monthly, {name}", *errors, change(usual)]


def surfaces(tab):
  """The rows of rules_report.surfaces in which a rule has a violation, in
  percent of the days."""
  cols = [c for c in tab if "below" in c]
  for (*start, rule), r in tab.iterrows():
    if (r[cols] > 0).any():
      shares = (DASH if pd.isna(r[c]) else f"{100 * r[c]:.1f}" for c in cols)
      yield [*(f"`{x}`" for x in start), f"`{rule}`", f"{r.days:.0f}", *shares]


def share(x):
  return DASH if pd.isna(x) else f"{100 * x:.1f}%"


def tested(scores, days, span):
  """White's rule with a test. scores: fallback.scores, by at least a chain, a
  rule and what it is compared with; days: fallback.days, by the same chain;
  span: what follows the chain in the index of the scores."""
  at = scores.index.names.index("rule") - len(span)
  scores = scores.sort_index()
  for key, d in days.iterrows():
    errors = [DASH] * 6
    if (*key, *span) in scores.index.droplevel(["rule", "against"]):
      mix, log = (
        scores.loc[(*key[:at], *span, rule)]
        for rule in ("white-or-rays", "white-or-rays-log")
      )
      means = *mix.base[["white", RULE]], mix.mix.iloc[0], log.mix.iloc[0]
      changes = (change(mix.loc[base]) for base in (RULE, "white"))
      errors = [*(f"{x:.3f}" for x in means), *changes]
    shares = d[["chains_fail", "pairs_fail", "changed", "nights_changed"]]
    yield [*(f"`{x}`" for x in key), *errors, *map(share, shares)]


def condition(tab):
  """tab: the shares of rules_log.py."""
  for key, r in tab.iterrows():
    start = (f"`{x}`" for x in key)
    yield [*start, f"{r.pairs:,.0f}", share(r.rays), share(r["log"])]


def falls(tab):
  """tab: rules_log.fall_sizes."""
  for key, r in tab.iterrows():
    sizes = ([r[f"{part}_{x}"] for x in ("median", "max")] for part in PLACES)
    sizes = [[DASH if pd.isna(x) else f"{x:.3f}" for x in xs] for xs in sizes]
    yield [
      *(f"`{x}`" for x in key),
      *(f"{r[c]:,.0f}" for c in ("pairs", "any")),
      *sizes[0],
      f"{r.inner:,.0f}",
      *sizes[1],
      DASH if pd.isna(r.half) else f"{r.half:.3f}",
      share(r.above),
      *(f"{r[c]:,.0f}" for c in ("asked", "forced")),
    ]


def failures(tab):
  """tab: the counts of rules_log.py on single stocks."""
  for key, r in tab.iterrows():
    key = key if isinstance(key, tuple) else (key,)
    medians = r[["theta", "rise", "slide", "growth"]]
    medians = (DASH if pd.isna(x) else f"{x:.2f}" for x in medians)
    counts = f"{r.pairs:,.0f}", f"{r.fail:,.0f}", share(r["share"])
    yield [*key, *counts, *(x.replace("-", MINUS) for x in medians)]


def sides(tab):
  """tab: rules_log.sides."""
  for key, r in tab.iterrows():
    yield [*key, *(f"{x:,.0f}" for x in r)]


def stocks(tab):
  """tab: stocks.levels, with the smiles that the main fit gives on calls."""
  own = tab.xs(("own", MAIN), level=("level", "fit")).index
  tab = tab.sort_index()
  for window, design in own:
    row = [f"{WINDOWS[window]}, *{design}*"]
    for level in LEVELS:
      row += pair(tab, (level, MAIN, window, design))
    yield [*row, change(tab.loc[("usual", MAIN, window, design)])]


def monthly(tabs):
  """The errors of every rule on the design `monthly`, before results and on
  ordinary days, each with the three levels. tabs: stocks.others by level."""
  tabs = {k: t.xs((MAIN, "monthly"), level=(0, 2)) for k, t in tabs.items()}
  at = [(tabs[level], window) for window in WINDOWS for level in LEVELS]
  names = next(iter(tabs.values())).index.unique("against")
  yield [f"`{RULE}`", *(f"{t.loc[(w, BASE), RULE]:.3f}" for t, w in at)]
  for name in names:
    yield [f"`{name}`", *(f"{t.loc[(w, name), 'base']:.3f}" for t, w in at)]


def tables(results):
  """The text of all tables."""
  rules, names = Path(results) / "rules-report", Path(results) / "stocks"

  def read(folder, name, *index):
    return pd.read_csv(folder / f"{name}.csv").set_index(list(index))

  at = "data", "design", "span", "against"
  power = read(rules, "against", *at)
  linear, own = (read(rules, f"against_{x}", *at) for x in ("linear", "own"))
  distances = read(rules, "against_mid", *at)
  what = "rule", "what", "where"
  where = "fit", "window", "design"
  levels = read(names, "levels", "level", *where)
  middle = read(names, "levels_mid", "level", *where)
  each = {"linear": "rules_linear", "power": "rules_power", "own": "rules"}
  every = {
    level: read(names, name, *where, "against").sort_index()
    for level, name in each.items()
  }
  closes = read(names, "monthly", "options", "window").reset_index()
  three = [f"`{BASE}`", f"`{RULE}`", "change"]
  sizes = [f"below {MINUS}{size:g}" for size in SIZES[1:]]
  counts = ["", "pairs of smiles", "distinct", *sizes, "of", "least"]
  errors = ["usual", f"`{BASE}`", "`shape`", "`white`", f"`{RULE}`"]
  gains = ["from usual", "outside the spread", f"from `{BASE}`"]
  chain = ["Data", "Chain"]
  shares = [
    f"{what}{where}, below {size}"
    for what in ("density", "calendar")
    for where in ("", " inside the quotes")
    for size in ("0", f"{MINUS}0.001")
  ]
  days = ["Closes"] + 3 * three + ["from usual"]
  parts = [
    (
      f"Rays against `{rule}`, the level a power of time: beyond two weeks, "
      "within two weeks; beyond them the linear level and the hidden expiry's",
      chain + 4 * [f"`{rule}`", f"`{RULE}`", "change"],
      one_rule(rule, power, linear, own),
    )
    for rule in ("white", "greater")
  ]
  parts += (
    (
      "Rays against the other rules that exclude arbitrage, beyond two weeks, "
      "the level a power of time",
      [*chain, f"`{RULE}`", *(x for r in FREE for x in (f"`{r}`", "change"))],
      free(power),
    ),
    (
      "Error of the local volatility beyond two weeks, in points, the level a "
      "power of time",
      [*chain, *(f"`{r}`" for r in LOCAL), "from usual"],
      local(
        read(rules, "local_rules", "data", "design"),
        (
          read(names, "local_rules", *where, "against"),
          read(names, "local", "level", *where),
        ),
      ),
    ),
    (
      "Violations of each rule",
      ["Rule", *counts],
      violations(read(rules, "distinct_all", *what)),
    ),
    (
      "Violations of each rule by fit",
      ["Fit", "Rule", *counts],
      violations(read(rules, "distinct_fit", "fit", *what)),
    ),
    (
      "Violations of White's rule by data",
      ["Data", "Rule", *counts],
      violations(
        read(rules, "distinct", "data", *what).query("rule == 'white'")
      ),
    ),
    (
      "Share of the days on which a surface has a violation, in percent",
      ["Data", "Clock", "Fit", "Chain", "Rule", "Days", *shares],
      surfaces(
        read(rules, "surfaces", "data", "clock", "fit", "design", "rule")
      ),
    ),
    (
      "The same on the single stocks, by close",
      ["Fit", "Window", "Chain", "Rule", "Closes", *shares],
      surfaces(read(names, "surfaces", *where, "rule")),
    ),
    (
      "Violations on the single stocks",
      ["Fit", "Rule", *counts],
      violations(read(names, "distinct", "fit", *what)),
    ),
    (
      "Single stocks: the linear level, the power of time, the hidden "
      "expiry's level",
      days,
      stocks(levels),
    ),
    ("The same by the distance to the mid", days, stocks(middle)),
    (
      "Every rule with the monthly expiries kept: before results, then on "
      "ordinary days, each with the same three levels",
      ["Rule", *2 * ["linear", "power", "hidden expiry's"]],
      monthly(every),
    ),
    (
      "Closes with the monthly expiries kept",
      ["Options", "Days", "closes", "too few", "nothing between", "scored"],
      ([str(x) for x in row] for row in closes.to_numpy()),
    ),
    (
      "Distance to the mid beyond two weeks, in half-spreads",
      chain + errors + gains + ["outside the spread"],
      mid(distances, power),
    ),
  )
  test = ["`white`", f"`{RULE}`", "`white-or-rays`", "`white-or-rays-log`"]
  test += [f"from `{RULE}`", "from `white`", "days that fail"]
  test += ["pairs that fail", "pairs that change", "nights with a change"]
  days = read(rules, "tested_days", "data", "clock", "fit", "design")
  main = days.index.get_level_values("clock") == "trading"
  coins = days.index.get_level_values("data").str.endswith(":calendar")
  days = days[main | coins].droplevel("clock")
  scores = read(
    rules, "tested", "data", "fit", "design", "span", "rule", "against"
  )
  for span, name in ((FAR, "beyond"), (NEAR, "within")):
    parts.append(
      (
        f"White's rule with a test, {name} two weeks, the level a power of "
        "time",
        ["Data", "Fit", "Chain", *test],
        tested(scores, days, (span,)),
      )
    )
  scores = read(names, "tested", "level", *where, "rule", "against")
  days = read(names, "tested_days", *where)
  for level in LEVELS:
    parts.append(
      (
        f"White's rule with a test on the single stocks, level: {level}",
        ["Fit", "Window", "Chain", *test],
        tested(scores.loc[level], days, ()),
      )
    )
  log = Path(results) / "rules-log"
  if (log / "condition.csv").exists():
    parts.append(
      (
        "Pairs of neighbors that satisfy the condition for averages along rays",
        ["Data", "Fit", "Chain", "pairs", "of V", "of log V"],
        condition(read(log, "condition", "data", "fit", "design")),
      )
    )
    size = ["fail", "median", "largest"]
    parts += (
      (
        "How far the total variance of White's rule falls, in points of "
        f"volatility: at any strike, then between quoted strikes{fit}",
        [
          *("Data", "Chain", "pairs", *size, *size, "half the spread"),
          *("falls above it", "asked", "forced by the quotes"),
        ],
        falls(read(log, name, "data", "design")),
      )
      for name, fit in (("falls", ""), (f"falls_{SECOND}", ", second fit"))
      if (log / f"{name}.csv").exists()
    )
  if (log / "stocks_sides.csv").exists():
    head = ["pairs", "that fail", "share", "theta", "rise", "slide", "growth"]
    for name, title, *index in (
      ("designs", "by chain", "window", "design"),
      ("theta", "by theta", "window", "steep"),
      ("dates", "by the days to both expiries", "window", "first", "second"),
    ):
      parts.append(
        (
          f"Where White's rule fails between quotes on single stocks, {title}",
          [*index, *head],
          failures(read(log, f"stocks_{name}", *index)),
        )
      )
    parts.append(
      (
        "Where it fails, and whether it does with the options out of the money",
        ["window", "side", "that fail", "with both fits", "fail in both"],
        sides(read(log, "stocks_sides", "window", "side")),
      )
    )
  return "\n".join(markdown(*part) for part in parts)


if __name__ == "__main__":
  print(tables(*sys.argv[1:2] or [DATA / "results"]))
