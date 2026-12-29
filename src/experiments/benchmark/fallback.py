"""White's rule with a test: point 12 of the additions to
docs/paper/protocol.md.

For each pair of neighboring kept expiries, `fails` says whether the rule
`white` has a negative density or a total variance that falls in time, at any
weight and at strikes between the quotes of both. If not, `white` prices the
hidden expiries between the two, else a rule that needs no such test: `rays` in
`white-or-rays`, `rays-log` in `white-or-rays-log`. Both come from the errors
and the checks of a run (rules_run.py, stocks.py), and nothing is fitted or
priced again.

- `scores`: their errors against those of `white` and of `rays`;
- `days`: how often a chain has a pair that fails, and how often the rule of a
  pair changes from one day to the next.
"""

import numpy as np
import pandas as pd

from .rules_report import BASE, RULE, SIZES, compare, cycles

TEST = "white"
MIXES = {"white-or-rays": RULE, "white-or-rays-log": "rays-log"}
NAMES = {RULE: "mix", BASE: "base"}  # in the columns of `scores`
NIGHT = pd.Timedelta(days=4)  # the longest between two days that follow


def fails(g):
  """Whether each pair of neighbors g fails the test."""
  found = g[[f"inner_{TEST}", f"growth_inner_{TEST}"]]
  return found.min(axis=1) < -SIZES[0]


def mixed(x, g, safe):
  """The errors x of the rule TEST on the pairs that pass, and of `safe` on
  the others. g has the checks of the pairs."""
  x = x[x.rule.isin([TEST, safe])]
  key = x.assign(design=x.part) if "part" in x else x
  at = [c for c in ("snapshot", "announcement", "window") if c in g]
  at += ["day", "clock", "fit", "design", "T0", "T1"]
  bad = pd.Series(fails(g).to_numpy(), pd.MultiIndex.from_frame(g[at]))
  if bad.index.has_duplicates:
    raise ValueError("A pair has two checks")
  bad = bad.reindex(pd.MultiIndex.from_frame(key[at])).to_numpy()
  if pd.isna(bad).any():
    raise ValueError("A pair has no check")
  return x[(x.rule == safe) == bad.astype(bool)]


def scores(x, g, by, compare=compare, value="power"):
  """The rules MIXES against `white` and `rays` on the errors x, at each level
  of the columns `by`. `compare` is that of rules_report.py or stocks.py, and
  its columns are named `mix` and `base` here."""
  rows = {}
  for name, safe in MIXES.items():
    mix = mixed(x, g, safe).assign(rule=RULE)
    for base in (TEST, RULE):
      # `compare` finds the two by the names that it knows.
      both = pd.concat([mix, x[x.rule == base].assign(rule=BASE)])
      for key, part in both.groupby(by, observed=True, sort=False):
        r = compare(part, value=value)
        rows[(*key, name, base)] = {NAMES.get(c, c): x for c, x in r.items()}
  names = pd.MultiIndex.from_tuples(rows, names=[*by, "rule", "against"])
  return pd.DataFrame([*rows.values()], names).sort_index()


def table(x, g):
  """`scores` on the errors x of an index or a coin by design, beyond and
  within two weeks."""
  span = np.where(x.beyond, "beyond 14d", "within 14d")
  return scores(x.assign(span=span), g, ["design", "span"])


def dated(g):
  """The pairs g with the source of each row, `name`, its day, `at`, and the
  two expiries, `first` and `last`. The name of a snapshot of an index or a
  coin ends with its time. The day of a stock has the close of New York, whose
  hour in UTC changes twice a year, so the expiries are rounded."""
  if "snapshot" in g:
    parts = g.snapshot.str.extract(
      r"^(.*?)(\d{8}(?:T\d{6})?)?Z?(?:\.parquet)?$"
    )
    name, stamp, unit = parts[0], parts[1].fillna(g.day), "min"
    at = pd.to_datetime(stamp.str.replace("T", "").str.ljust(14, "0"))
  else:
    name, at, unit = g.announcement + g.window, pd.to_datetime(g.day), "D"
  first, last = (
    (at + pd.to_timedelta(365 * g[c], "D")).dt.round(unit) for c in ("T0", "T1")
  )
  return g.assign(name=name, at=at, first=first, last=last)


def days(g, by):
  """For each level of the columns `by` of the pairs g: the chains, one a day,
  and the share of them with a pair that `fails`; the pairs, and the share of
  them that does; the pairs that are neighbors on the day before too, at most
  NIGHT earlier, and the share of them whose rule changes (`changed`); the
  chains with such a pair (`nights`), and the share of them in which one
  changes. A day counts once for each of its designs `cycle-1` to
  `cycle-3`."""
  g = dated(g).assign(bad=fails(g))
  each = g[["name", "at"]].drop_duplicates().sort_values("at")
  each["before"] = each.groupby("name")["at"].shift()
  gap = each["at"].dt.normalize() - each.before.dt.normalize()
  g = g.merge(each[gap <= NIGHT], how="left", on=["name", "at"])
  same = ["name", "clock", "fit", "design", "first", "last"]
  old = g[[*same, "at", "bad"]].rename(columns=dict(at="before", bad="old"))
  g = g.merge(old, how="left", on=[*same, "before"], validate="m:1")
  g["held"] = g.old.notna()
  g["changed"] = g.held & (g.old != g.bad)
  g = cycles(g)
  by, chain = [*by], [*by, "name", "at", "part"]
  chains = g.groupby(chain, observed=True)[["bad", "held", "changed"]].any()
  chains, pairs = (t.groupby(by, observed=True) for t in (chains, g))
  held, nights = pairs.held.sum(), chains.held.sum()
  return pd.DataFrame(
    dict(
      chains=chains.size(),
      chains_fail=chains.bad.mean(),
      pairs=pairs.size(),
      pairs_fail=pairs.bad.mean(),
      followed=held,
      changed=pairs.changed.sum() / held,
      nights=nights,
      nights_changed=chains.changed.sum() / nights,
    )
  )
