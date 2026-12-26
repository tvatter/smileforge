"""Every number of Sections 4 to 6 of the article, and the rows of its tables.

  python -B docs/paper/numbers/make_numbers.py RESULTS [--extra DIR] \
    [--white DIR] [--out DIR]

It needs the evaluation code (experiments.benchmark, src on the path) and the
quotes ($SMILEFORGE_DATA). RESULTS is the folder of a run: the data sets in
rules-DATASET/{errors,gaps,smiles}.parquet, the tables of rules_report.py in
rules-report/, and the single stocks in stocks-2/. The errors, the means over
days and the bootstrap by weeks are those of rules_report.py. The program writes
numbers.tex, with one macro for each number of the text, and tables/*.tex; the
other tables of the supplement come from rules_tex.py.

Until a run has everything, some numbers have provisional sources:

- a data set without its folder is read from the tables in rules-report/;
- White's rule, the failures by day, the distance to the middle of the spread
  and the complete rule on stocks are read from --extra, a run with these
  additions, if RESULTS does not have them;
- for the other markets White's rule comes from --white, a sample of days
  (new-DATASET.parquet), and is scaled by the ratio of the errors along rays on
  all days and on the days of the sample;
- the rows of the chain `cycle` are dashes.

Such numbers are printed in gray, by \\pending{...}.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.benchmark import rules_report as rr
from experiments.benchmark import stocks as st

PAPER = Path(__file__).resolve().parents[1]
WHITE = "white"
DATA = {  # name in the tables, days that served to choose the level
  "spx-2023-24": (r"SPX, 2023--2024$^\dagger$", "June 2023--Dec.\\ 2024"),
  "spx-2026": ("SPX, 2026", "Jan.--Dec.\\ 2026"),
  "ndx": ("Nasdaq-100", "June 2023--Dec.\\ 2026"),
  "rut": ("Russell 2000", "June 2023--Dec.\\ 2026"),
  "btc-2022-24": ("Bitcoin", "2022--2024"),
  "eth-2022-24": ("Ether", "2022--2024"),
}
KEY = dict(zip(DATA, ("Old", "Spx", "Ndx", "Rut", "Btc", "Eth")))
EXTRA = ("spx-dev", "spx-test", "btc-test", "eth-test", "crypto-dev")
CHAIN = {
  "cycle": "cycle",
  "monthlies": "monthly",
  "thin-0.4": "$2.2$",
  "thin-0.8": "$5$",
}
CH = {
  "one-out": "Full",
  "cycle": "Cycle",
  "monthlies": "Mon",
  "thin-0.4": "Two",
  "thin-0.8": "Five",
}
SPARSE = ("thin-0.4", "thin-0.8")
FREE = (
  "rays",
  "rays-variance",
  "normal",
  "quantiles",
  "diffusion",
  "implicit",
  "bass",
  "blend",
)
LOOSE = ("usual", "strike", WHITE, "d1", "d2", "shape", "rays-log")
RULES = tuple(dict.fromkeys((*FREE, *LOOSE)))
if WHITE not in rr.ORDER:  # an older rules_report
  rr.ORDER.append(WHITE)
COLS = [
  "snapshot",
  "day",
  "underlying",
  "clock",
  "design",
  "fit",
  "e",
  "T",
  "T0",
  "T1",
  "region",
  "rule",
  "n",
  "n_vol",
  *rr.LEVELS.values(),
  "vol_err",
  "vol_power",
  "vol_own",
  "level",
  "power_level",
  "own_level",
  "cut",
]
numbers, notes = {}, []


def put(name, value, digits=0, pending=False, sign=False, scale=1):
  """The macro \\nName. Without `sign` the size of the number is printed."""
  assert name.isalpha(), name
  assert name not in numbers, name
  x = scale * value
  text = f"{x if sign else abs(x):,.{digits}f}".replace(",", "{,}")
  text = text.replace("-", r"\ensuremath{-}")
  numbers[name] = rf"\pending{{{text}}}" if pending else text


def pct(name, value, **k):
  put(name, value, scale=100, **k)


def load(root, ds):
  """The errors (LSCW, main clock), smiles and all gaps of a data set."""
  d = root / f"rules-{ds}"
  f = [("fit", "=", "lscw")]
  x = pq.read_table(d / "errors.parquet", columns=COLS, filters=f).to_pandas()
  x = x[x.clock == rr.main_clock(x)]
  if x.design.str.startswith("cycle-").any():
    x = rr.cycles(x)
  if "part" not in x:
    x = x.assign(part=x.design)  # as rr.cycles does for the other designs
  s = pq.read_table(d / "smiles.parquet", filters=f).to_pandas()
  for t in (x, s):
    t["maturity"] = pd.cut(
      t["T"] * 365, *rr.MATURITY[:1], labels=rr.MATURITY[1]
    )
  x["beyond"] = x["T"] * 365 > rr.SHORT
  return x, s, pd.read_parquet(d / "gaps.parquet")


def far(x):
  """Mean errors beyond two weeks by design and rule, `usual` included, and
  the same for points of volatility."""
  x = x[x.beyond]
  out = {}
  for unit in ("", "vol_"):
    parts = {}
    for design, g in x.groupby("design", observed=True):
      p, e = rr.daily(g, unit + "power"), rr.daily(g, unit + "err")
      parts[design] = p.mean().rename({}).to_dict() | {
        "usual": e["strike"].mean()
      }
    out[unit] = pd.DataFrame(parts).T
  return out[""], out["vol_"]


def white(folder, ds, errors):
  """White's rule by design, scaled to all days (see the docstring)."""
  if folder is None:
    raise SystemExit(f"{ds} has no errors of White's rule: --white is needed")
  f = pd.read_parquet(folder / f"new-{ds}.parquet")
  f = f[~f.short & f.rule.isin(["rays", "white"])]
  g = f.groupby(["design", "rule", "day"])[["n", "out"]].sum()
  m = (g.out / g.n).groupby(["design", "rule"]).mean().unstack()
  notes.append(
    f"white {ds}: {f.day.nunique()} days, raw "
    + ", ".join(f"{d} {r.white:.3f}/{r.rays:.3f}" for d, r in m.iterrows())
  )
  return (m.white / m.rays).reindex(errors.index) * errors.rays


def published(root, name, ds):
  return pd.read_csv(root / "rules-report" / f"{name}.csv").query("data == @ds")


def market(root, ds, args):
  """All that the text and the tables need of one market."""
  out = dict(pending=False)
  if (root / f"rules-{ds}" / "errors.parquet").exists():
    x, s, g = load(root, ds)
    out["err"], out["vol"] = far(x)
    pairs = {}
    for design, t in x[x.beyond].groupby("design", observed=True):
      pairs[design, "usual"] = rr.compare(t, value="power", against="err")
      pairs[design, "same"] = rr.compare(t, value="power")
      pairs[design, "own"] = rr.compare(t, value="own")
      pairs[design, "linear"] = rr.compare(t)
    out["pairs"] = pd.DataFrame(pairs).T
    full = x[x.design == "one-out"]
    out["full"] = rr.compare(full, value="power", against="err")
    out["fullsame"] = rr.compare(full, value="power")
    first = x[x.maturity == rr.MATURITY[1][0]]
    out["short"] = {
      (d, k): rr.compare(t, value="power", **v)
      for d, t in first.groupby("design", observed=True)
      for k, v in (("usual", dict(against="err")), ("same", {}))
    }
    out["level"] = level(x)
    out["days"] = x.day.nunique()
    out["expiries"] = (
      s[s.clock == rr.main_clock(s)].groupby("snapshot").size().mean()
    )
    out["lines"] = rr.lines(s).droplevel(0).loc["beyond 14d"]
    if rr.is_index(x):
      out["gamma"] = rr.exponents(s).droplevel(0)
      out["skew"] = rr.skews(x, s)
      out["skewfar"] = rr.skews(x[x.beyond].assign(maturity="far"), s)
      out["bymat"] = {
        d: (
          rr.daily(t, "err", ("maturity",))["strike"]
          .groupby("maturity", observed=True)
          .mean(),
          rr.daily(t, "power", ("maturity",))
          .groupby("maturity", observed=True)
          .mean(),
        )
        for d, t in x.groupby("design", observed=True)
      }
    out["gaps"] = g.assign(data=ds)
  else:
    out["pending"] = True
    notes.append(f"{ds}: from RESULTS/rules-report, the published run")
    e = published(root, "rules", ds).set_index("rule").drop(columns="data")
    designs = [d for d in CH if d in e and e[d].notna().any()]
    out["err"] = e[designs].T
    lv = published(root, "levels", ds).query("fit == 'lscw'")
    lv = lv.set_index(["design", "level"])
    out["pairs"] = lv.rename(index={"power": "same"}, level="level")
    v = published(root, "levels_points", ds).set_index(["design", "level"])
    out["vol"] = pd.DataFrame(
      {
        "rays": v.rays.xs("power", level="level"),
        "strike": v.strike.xs("power", level="level"),
        "usual": v.strike.xs("usual", level="level"),
      }
    )
    c = published(root, "fourth", ds)
    c = c[c.since.isna() & (c.claim == "4c")].iloc[0]
    out["full"] = c.to_dict()
    n = published(root, "sample", ds).iloc[0]
    out["days"], out["expiries"] = n.days, n.expiries
    out["lines"] = (
      published(root, "lines", ds).set_index("maturity").loc["beyond 14d"]
    )
  err = out["err"]
  out["white pending"] = WHITE not in err
  extra = args.extra / f"rules-{ds}"
  if WHITE not in err and (extra / "errors.parquet").exists():
    x, _, g = load(args.extra, ds)
    if (root / f"rules-{ds}" / "errors.parquet").exists():
      # only the chains of the published run: on 9 July 2024 the source has
      # quotes at strikes that no contract has, and the earlier program refused
      # two fits of that day that the later one accepts
      key = ["day", "design"]
      kept = load(root, ds)[0][key].drop_duplicates()
      lost = x[key].drop_duplicates().merge(kept, how="left", indicator=True)
      lost = lost[lost._merge != "both"]
      notes.append(
        f"{ds}: chains only in the additional run, left out: "
        f"{lost[key].values.tolist()}"
      )
      x = x.merge(kept, on=key)
    e = far(x)[0]
    assert np.allclose(e.rays, err.rays[e.index], atol=2e-3, rtol=0)
    err[WHITE] = e[WHITE]
    out["extra gaps"] = g.assign(data=ds)
  elif WHITE not in err:
    err[WHITE] = white(args.white, ds, err)
  return out


def level(x):
  """Mean size of the error of the volatility at the money, in percent, at the
  hidden expiries within and beyond two weeks, and the shares too high."""
  one = x[x.rule == rr.RULE].drop_duplicates(["snapshot", "design", "e"])
  lin = 50 * np.log(one.level / one.own_level)
  pw = 50 * np.log(one.power_level / one.own_level)
  t = one.assign(linear=lin.abs(), power=pw.abs(), high=lin > 0, mean=lin)
  return t.groupby(["design", "beyond"])[
    ["linear", "power", "high", "mean"]
  ].mean()


def cell(x, digits=3, pending=False, bold=False):
  if pd.isna(x):
    return "--"
  t = f"{x:.{digits}f}"
  t = rf"\textbf{{{t}}}" if bold else t
  return rf"\pending{{{t}}}" if pending else t


def table(m, rules, extra=None):
  """Rows: market and chain; columns: the rules, the smallest error in bold.
  With `extra`, a last cell with a change."""
  lines = []
  for i, (ds, (label, _)) in enumerate(DATA.items()):
    if i:
      lines.append(r"\addlinespace[2pt]")
    e = m[ds]["err"]
    for d, chain in CHAIN.items():
      if d not in e.index:
        if d == "cycle" and "monthlies" in e.index:
          n = len(rules) + bool(extra)
          lines.append(
            " & ".join([label, chain, *[r"\pending{--}"] * n]) + r"\\"
          )
          label = ""
        continue
      r = e.loc[d, list(rules)].astype(float)
      best = f"{r.min():.3f}"
      xs = [
        cell(
          v,
          pending=m[ds]["pending"] or (q == WHITE and m[ds]["white pending"]),
          bold=f"{v:.3f}" == best,
        )
        for q, v in r.items()
      ]
      if extra:
        xs.append(extra(m[ds], d))
      lines.append(" & ".join([label, chain, *xs]) + r"\\")
      label = ""
  return lines


def change(q, d):
  c = q["pairs"].loc[(d, "usual")]

  def f(v):
    n = round(100 * v)
    return f"{n:+d}" if n else "0"

  t = f"${f(c.change)}$ [${f(c.change_lo95)}$, ${f(c.change_hi95)}$]"
  return rf"\pending{{{t}}}" if q["pending"] else t


def pend(text, on):
  return rf"\pending{{{text}}}" if on else text


def span(name, values, pending=False, digits=0, low="Lo", high="Hi"):
  """The least and the largest size of some changes, in percent."""
  v = [100 * abs(x) for x in values]
  put(name + low, min(v), digits, pending)
  put(name + high, max(v), digits, pending)


def samples(m, save):
  """Table 1, and the days of each market."""
  lines = []
  for ds, (label, period) in DATA.items():
    q = m[ds]
    label = label.partition(",")[0]
    label += r"$^\dagger$" if ds == "spx-2023-24" else ""
    cells = (f"{q['days']:,.0f}", f"{q['expiries']:.0f}")
    lines.append(
      " & ".join([label, period, *(pend(c, q["pending"]) for c in cells)])
      + r"\\"
    )
  save("samples", lines)


def comparisons(m, save):
  """Tables 2 and 3, and the numbers of 5.1 to 5.3 on the six markets."""
  save("free", table(m, FREE))
  save("loose", table(m, ("rays", *LOOSE), change))
  # every row in which another rule that excludes arbitrage is closer
  for ds, q in m.items():
    for d in q["err"].index:
      r = q["err"].loc[d, list(FREE)].astype(float)
      if r.idxmin() != "rays" and d != "one-out":
        notes.append(
          f"closer than rays: {ds} {d}: "
          + ", ".join(
            f"{k} {100 * (v / r.rays - 1):+.1f}%"
            for k, v in r.items()
            if v < r.rays
          )
        )

  def ratio(ds, d, rule, base="rays"):
    return float(m[ds]["err"].loc[d, rule] / m[ds]["err"].loc[d, base])

  spx, indexes, coins = (
    ("spx-2023-24", "spx-2026"),
    ("ndx", "rut"),
    ("btc-2022-24", "eth-2022-24"),
  )
  sparse = [(ds, d) for ds in DATA for d in SPARSE]
  some = any(m[ds]["pending"] for ds in DATA)
  assert all(
    m[ds]["err"].loc[d, list(FREE)].astype(float).idxmin() == "rays"
    for ds, d in sparse
  ), "5.2 says so"
  # 5.2, on the sparse chains: errors above those along rays
  span("FreeVar", [ratio(*k, "rays-variance") - 1 for k in sparse], some)
  span(
    "FreeNormal",
    [ratio(*k, r) - 1 for k in sparse for r in ("normal", "quantiles")],
    some,
  )
  rest = [
    ratio(*k, r)
    for k in sparse
    for r in ("diffusion", "implicit", "bass", "blend")
  ]
  put("FreeRestLo", min(rest), 1, some)
  put("FreeRestHi", max(rest), 1, some)
  model_free = [
    ratio(ds, d, r)
    for ds in spx
    for d in SPARSE
    for r in ("quantiles", "implicit", "bass", "blend")
  ]
  put("MoreLo", min(model_free), 1)
  put("MoreHi", max(model_free), 1)
  both = ("normal", "quantiles")
  gain = [1 - ratio(ds, "monthlies", r) for ds in spx for r in both]
  assert min(gain) > 0
  span("MonSpx", gain)
  span(
    "MonRut",
    [1 - ratio("rut", "monthlies", r) for r in both],
    m["rut"]["pending"],
  )
  span(
    "MonNdx",
    [ratio("ndx", "monthlies", r) - 1 for r in both],
    m["ndx"]["pending"],
  )
  assert all(
    ratio("rut", "monthlies", r) < 1 < ratio("ndx", "monthlies", r)
    for r in both
  )

  # 5.3, against the usual rule and the same level at equal strike
  def get(ds, d, k):
    return float(m[ds]["pairs"].loc[(d, k), "change"])

  for name, sets in (("Spx", spx), ("Index", indexes), ("Coin", coins)):
    pending = any(m[ds]["pending"] for ds in sets)
    values = [get(ds, d, "usual") for ds in sets for d in SPARSE]
    assert max(values) < 0
    span("Usual" + name, values, pending)
  span("Old", [get("spx-2023-24", d, "usual") for d in SPARSE])
  span("New", [get("spx-2026", d, "usual") for d in SPARSE])
  for d in SPARSE:
    put(f"PointsUsual{CH[d]}", m["spx-2026"]["vol"].loc[d, "usual"], 2)
    put(f"PointsRays{CH[d]}", m["spx-2026"]["vol"].loc[d, "rays"], 2)
  for ds in coins:
    put(f"PointsUsual{KEY[ds]}", m[ds]["vol"].loc["thin-0.8", "usual"], 1)
    put(f"PointsRays{KEY[ds]}", m[ds]["vol"].loc["thin-0.8", "rays"], 1)
  full = [m[ds]["err"].loc["one-out"] for ds in (*spx, *indexes)]
  put("FullIndex", max(abs(e["usual"] - e["rays"]) for e in full), 3, some)
  for ds in coins:
    pct(f"Full{KEY[ds]}", get(ds, "one-out", "usual"))
  every = [(ds, d) for ds in coins for d in ("one-out", *SPARSE)]
  span("CoinLevel", [ratio(*k, "strike", "usual") - 1 for k in every])
  span("CoinRays", [get(*k, "same") for k in every])
  level = [ratio(ds, d, "strike", "usual") - 1 for ds in spx for d in SPARSE]
  assert min(level) < 0 < max(level)
  pct("SpxLevelBest", min(level))
  pct("SpxLevelWorst", max(level))
  alone = [get(ds, d, "linear") for ds in spx for d in SPARSE]
  assert min(alone) < 0 < max(alone)
  pct("SpxRaysBest", min(alone))
  pct("SpxRaysWorst", max(alone))
  own = [get(ds, d, "own") for ds in DATA for d in SPARSE]
  span("Own", own, some)
  # 5.3, against the accurate rules without a guarantee
  close = {
    (k, r): ratio(*k, r) - 1
    for k in sparse
    for r in (WHITE, "d1", "d2", "shape", "rays-log")
  }
  n = {
    r: sum(close[k, r] < 0 for k in sparse)
    for r in (WHITE, "shape", "rays-log")
  }
  notes.append(
    f"sparse chains of {len(sparse)} on which a rule is closer than rays: {n}"
  )
  put("LogCloser", n["rays-log"], 0, some)
  put("SparseRows", len(sparse))
  put("ScaledCloser", n[WHITE] + n["shape"], 0, True)
  put("ScaledRows", 2 * len(sparse))
  put(
    "LogBest",
    100 * min(v for (_, r), v in close.items() if r == "rays-log"),
    0,
    some,
  )
  put("CloseBest", 100 * min(close.values()), 0, True)
  put("CloseWorst", 100 * max(close.values()), 0, some)
  notes.append(
    "closest and farthest: "
    + str(min(close, key=close.get))
    + str(max(close, key=close.get))
  )
  coin = [v for (k, _), v in close.items() if k[0] in coins]
  put("CloseCoin", np.ceil(100 * max(abs(v) for v in coin)), 0, True)
  delta = [v for (_, r), v in close.items() if r in ("d1", "d2")]
  assert min(delta) < 0 < max(delta)
  put("DeltaBest", 100 * min(delta), 0, some)
  put("DeltaWorst", 100 * max(delta), 0, some)
  assert all(
    e["rays-variance"] > e["rays"]
    for ds in DATA
    for d, e in m[ds]["err"].iterrows()
    if d != "one-out"
  ), "2.3 says so"
  notes.append(f"the same on the coins: {min(coin):+.3f} to {max(coin):+.3f}")
  # 5.1, the claims that failed
  first = [get("spx-2023-24", d, "linear") for d in SPARSE]
  assert min(first) > 0
  put("FirstTwo", 100 * first[0])
  put("FirstFive", 100 * first[1])
  same = [m[ds]["fullsame"]["change"] for ds in coins]
  put("CoinFullBtc", 100 * same[0])
  put("CoinFullEth", 100 * same[1])
  put("RutFull", m["rut"]["full"]["diff"], 4, m["rut"]["pending"])
  # Section 4, the level
  for d, name in (("one-out", "Full"), ("thin-0.8", "Five")):
    r = m["spx-2026"]["level"].loc[(d, True)]
    put(f"LevelLinear{name}", r.linear, 2 if name == "Full" else 1)
    put(f"LevelPower{name}", r.power, 2 if name == "Full" else 1)
  gap = [
    m[ds]["level"].loc[(d, True)]
    for ds in DATA
    if "level" in m[ds]
    for d in SPARSE
  ]
  assert all(r.power < r.linear for r in gap)


def violations(root, m, save):
  """5.3: distinct pairs of neighboring expiries with a negative density, over
  both fits, all chains and both clocks."""
  g = [m[ds]["gaps"] for ds in DATA if "gaps" in m[ds]]
  for ds in EXTRA:
    g.append(
      pd.read_parquet(root / f"rules-{ds}" / "gaps.parquet").assign(data=ds)
    )
  g = pd.concat(g)
  missing = any("gaps" not in m[ds] for ds in DATA)
  key = ["underlying", "day", "T0", "T1"]
  put("Pairs", len(g.drop_duplicates(key)), 0, missing)
  put("Smiles", len(g), 0, missing)
  counts = {}
  found = [WHITE] if f"g_{WHITE}" in g else []
  for r in ("rays", "strike", "d1", "d2", "shape", "rays-log", *found):
    bad = g[g[f"g_{r}"] < -1e-9]
    inside = bad[bad[f"quoted_{r}"].astype(bool)]
    counts[r] = [len(t.drop_duplicates(key)) for t in (bad, inside)]
  assert counts["rays"] == [0, 0]
  names = {
    "strike": "Usual",
    "d1": "DOne",
    "d2": "DTwo",
    "shape": "Shape",
    "rays-log": "Log",
  }
  for r, name in names.items():
    put(f"Bad{name}", counts[r][0], 0, missing)
    put(f"Quoted{name}", counts[r][1], 0, missing)
  reach = g.groupby("fit").reach.max()
  put("ReachFirst", reach["lscw"], 1, missing)
  put("ReachSecond", reach["cvi"], 1, missing)


def failing(y, r):
  """The gaps y in which the rule r has arbitrage at some date and strike: a
  negative density, or a total variance that falls in time."""
  bad = y[f"g_{r}"] < -1e-9
  if f"growth_{r}" in y:
    bad |= y[f"growth_{r}"] < -1e-9
  return bad


def failing_quoted(y, r):
  """The same at strikes between the quotes of both smiles. Without the least
  values there (a run before 25 December), only the strike of the least density
  is looked at."""
  if f"inner_{r}" not in y:
    return (y[f"g_{r}"] < -1e-9) & y[f"quoted_{r}"].astype(bool)
  bad = y[f"inner_{r}"] < -1e-9
  if f"growth_inner_{r}" in y:
    bad |= y[f"growth_inner_{r}"] < -1e-9
  return bad


def surfaces(m, save):
  """Table 4: the share of the days on which the surface of a rule has
  arbitrage, with the first fit and the main clock."""
  order = ("rays", "strike", WHITE, "d1", "d2", "shape", "rays-log")
  chains = {
    "all": "all expiries",
    "cycle": "cycle",
    "thin-0.4": "factor $2.2$",
    "thin-0.8": "factor $5$",
  }
  share, lines = {}, []
  for ds in ("spx-2026", *(d for d in DATA if d != "spx-2026")):
    label, extra = DATA[ds][0], m[ds].get("extra gaps")
    main = m[ds].get("gaps", extra)
    if lines:
      lines.append(r"\addlinespace[2pt]")
    for design, chain in chains.items():
      cells, some = [], False
      if design in ("cycle", "thin-0.8") and ds not in (
        "spx-2026",
        "btc-2022-24",
      ):
        continue
      if design == "cycle" and ds == "btc-2022-24":
        continue
      for r in order:
        g = (
          main
          if f"inner_{r}" in main or extra is None or f"inner_{r}" not in extra
          else extra
        )
        if f"g_{r}" not in g:  # until the rerun
          cells.append(pend("--", True))
          continue
        y = g[(g.fit == "lscw") & (g.clock == rr.main_clock(g))]
        y = (
          y[y.design.str.replace(r"-\d$", "", regex=True) == design]
          if design == "cycle"
          else y[y.design == design]
        )
        if not len(y):
          cells.append(pend("--", True))
          continue
        days = y.snapshot.nunique()
        v = [
          100 * y[f(y, r)].snapshot.nunique() / days
          for f in (failing, failing_quoted)
        ]
        share[ds, design, r] = v
        text = "0" if v[0] == 0 else f"{v[0]:.0f} ({v[1]:.0f})"
        text = text.replace("0 (0)", "$<1$ (0)") if 0 < v[0] < 0.5 else text
        cells.append(pend(text, g is extra or f"inner_{r}" not in g))
        some = days
      lines.append(" & ".join([label, chain, *cells]) + r"\\")
      label = ""
      if some:
        notes.append(f"surfaces {ds} {design}: {some} days")
  save("surfaces", lines)
  for name, r in (
    ("White", WHITE),
    ("Shape", "shape"),
    ("DTwo", "d2"),
    ("DOne", "d1"),
  ):
    for key, design in (
      ("All", "all"),
      ("Two", "thin-0.4"),
      ("Five", "thin-0.8"),
    ):
      v = share["spx-2026", design, r]
      put(f"Days{name}{key}", v[0], 0, True)
      put(f"Days{name}{key}Quoted", v[1], 0, True)
      put(f"DaysBtc{name}{key}", share["btc-2022-24", design, r][0], 0, True)
  # White's rule between all expiries, elsewhere than on SPX in 2026
  others = [share[d, "all", WHITE][0] for d in ("spx-2023-24", "ndx", "rut")]
  coins = [share[d, "all", WHITE][0] for d in ("btc-2022-24", "eth-2022-24")]
  put("DaysWhiteOtherLo", min(others), 0, True)
  put("DaysWhiteOtherHi", max(others), 0, True)
  put("DaysWhiteCoins", max(coins), 0, True)
  assert share["spx-2026", "all", WHITE][0] > max(others) > max(coins)
  assert all(
    v == [0, 0] for (_, _, r), v in share.items() if r in ("rays", "strike")
  ), "5.3 says so"
  assert all(
    v[0] < 0.5 and v[1] == 0
    for (_, _, r), v in share.items()
    if r == "rays-log"
  ), "5.3 says so"
  g = m["spx-2026"].get("extra gaps", m["spx-2026"]["gaps"])
  g = g[(g.fit == "lscw") & (g.clock == rr.main_clock(g)) & (g.design == "all")]
  assert not g.duplicated(["snapshot", "T0", "T1"]).any()
  for name, r in (("White", WHITE), ("Shape", "shape")):
    y = failing(g, r)  # the pairs of the first row of Table 4
    pct(f"PairShare{name}", y.mean(), pending=True)
    notes.append(
      f"pairs with all expiries kept, first fit, SPX 2026, {r}: "
      f"{y.sum()} of {len(y)}"
    )
  notes.append(
    "days with arbitrage, equal strike and log V: "
    + str(
      {
        k: v
        for k, v in share.items()
        if k[2] in ("strike", "rays-log") and v[0]
      }
    )
  )


def intervals(m, args, save):
  """Supplement: rays against the other rules that exclude arbitrage."""
  lines = []
  for ds, (label, _) in DATA.items():
    if lines:
      lines.append(r"\addlinespace[2pt]")
    have = (args.results / f"rules-{ds}" / "errors.parquet").exists()
    x = load(args.results, ds)[0] if have else None
    for d, chain in CHAIN.items():
      if d not in m[ds]["err"].index:
        continue
      cells = []
      for r in ("rays-variance", "normal", "quantiles"):
        s = None if x is None else x[x.beyond & (x.design == d)]
        if s is None or not len(s):
          v = m[ds]["err"].loc[d]
          cells.append(pend(f"${100 * (v.rays / v[r] - 1):+.0f}$", True))
          continue
        c = rr.compare(s, base=r, value="power")
        cells.append(
          f"${100 * c['change']:+.0f}$ [${100 * c['change_lo95']:+.0f}$, "
          f"${100 * c['change_hi95']:+.0f}$]"
        )
        if d != "monthlies" and c["change_hi95"] >= 0:
          notes.append(
            f"interval contains zero: {ds} {d} {r} {c['change']:+.3f} "
            f"[{c['change_lo95']:+.3f}, {c['change_hi95']:+.3f}]"
          )
      lines.append(" & ".join([label, chain, *cells]) + r"\\")
      label = ""
  save("intervals", lines)


def local(root, m, save):
  """5.4: the local volatility of a sparse chain against the full chain's."""
  t = pd.read_csv(root / "rules-report" / "local_rules.csv").set_index(
    ["data", "design"]
  )
  v = [t.loc[(ds, d), "change"] for ds in DATA for d in SPARSE]
  assert max(t.loc[(ds, d), "change_hi95"] for ds in DATA for d in SPARSE) < 0
  span("LocalGain", v, any(m[ds]["pending"] for ds in DATA))
  shape = [
    1 - t.loc[(ds, d), "shape"] / t.loc[(ds, d), "rays"]
    for ds in DATA
    for d in SPARSE
  ]
  assert min(shape) > 0
  put("LocalShape", 100 * max(shape), 0, any(m[ds]["pending"] for ds in DATA))
  for d in SPARSE:
    for name, c in (("Usual", "usual"), ("Rays", "rays")):
      put(f"LocalPoints{name}{CH[d]}", t.loc[("spx-2026", d), c], 2)


def maturities(root, m, save):
  """Table 5 and the numbers of 5.4."""
  q = m["spx-2026"]
  classes = rr.MATURITY[1]

  def row(label, xs, n):
    return label + " & " + " & ".join(cell(x, n) for x in xs) + r"\\"

  lines = [row(r"Exponent $\gamma$", q["gamma"].reindex(classes).g, 2)]
  for d in SPARSE:
    lines.append(r"\addlinespace")
    lines.append(
      r"\multicolumn{5}{@{}l}{\emph{Listed expiries spaced by a factor "
      + CHAIN[d]
      + r"}}\\"
    )
    s = q["skew"].loc[d].reindex(classes)
    usual, power = (t.reindex(classes) for t in q["bymat"][d])
    lines.append(row(r"Skew, equal strike (\%)", s.strike_size, 1))
    lines.append(row(r"Skew, rays (\%)", s.rays_size, 1))
    lines.append(row("Prices, usual rule", usual, 3))
    lines.append(row("Prices, equal strike", power.strike, 3))
    lines.append(row("Prices, rays", power.rays, 3))
  save("maturity", lines)
  g = q["gamma"].g
  put("GammaShort", g[classes[0]], 1)
  put("GammaLong", g[classes[-1]], 1)
  old = m["spx-2023-24"]["gamma"].g
  e = pd.read_csv(root / "rules-report" / "exponents.csv")
  e = e[
    e.data.isin(["spx-dev", "spx-2023-24", "spx-test"])
    & e.maturity.eq(classes[0])
  ]
  assert len(e) == 3
  put("GammaShortLo", e.g.min(), 1)
  put("GammaShortHi", e.g.max(), 1)
  put("GammaOldShort", old[classes[0]], 1)
  put("GammaOldMid", old[classes[1]], 1)
  for ds in ("spx-2026", "btc-2022-24", "eth-2022-24"):
    r = m[ds]["lines"]
    digits = 1 if ds == "spx-2026" else 0
    put(f"LineRays{KEY[ds]}", r.rays, digits)
    put(f"LineStrike{KEY[ds]}", r.strike, digits)
    put(f"LineDays{KEY[ds]}", 100 * r.closer)
  for ds in ("spx-2023-24", "spx-2026"):
    for d in SPARSE:
      put(
        f"Skew{KEY[ds]}{CH[d]}Strike",
        m[ds]["skewfar"].loc[(d, "far"), "strike_size"],
      )
      put(
        f"Skew{KEY[ds]}{CH[d]}Rays",
        m[ds]["skewfar"].loc[(d, "far"), "rays_size"],
      )
      put(
        f"Short{KEY[ds]}{CH[d]}",
        100 * m[ds]["short"][d, "same"]["change"],
        sign=False,
      )
      assert m[ds]["short"][d, "same"]["change"] > 0
  long = [q["bymat"][d][1].loc[c] for d in SPARSE for c in classes[2:]]
  span("LongSame", [r.rays / r.strike - 1 for r in long])
  usual = [q["bymat"][d][0].loc[c] for d in SPARSE for c in classes[2:]]
  span("LongUsual", [r.rays / u - 1 for r, u in zip(long, usual)])
  pm = pd.read_csv(root / "rules-report" / "power_maturity.csv")
  pm = pm[
    pm.maturity.eq(classes[0])
    & pm.design.isin(SPARSE)
    & pm.data.isin(["spx-2023-24", "spx-2026", "ndx", "rut"])
  ]
  near = [
    r[c] / r.rays - 1 for _, r in pm.iterrows() for c in ("normal", "quantiles")
  ]
  assert len(pm) == 8
  assert max(near) < 0
  put("ShortFreeHi", 100 * min(near), 0, True)
  # the clock on the full chains: trading against calendar time
  f = [("fit", "=", "lscw"), ("design", "=", "one-out"), ("rule", "=", rr.RULE)]
  for ds in ("spx-2026", "btc-2022-24", "eth-2022-24"):
    x = pq.read_table(
      root / f"rules-{ds}" / "errors.parquet", columns=COLS, filters=f
    ).to_pandas()
    if ds == "spx-2026":
      c = rr.clocks(x[x["T"] * 365 <= rr.SHORT])
      put("ClockCalendar", c["calendar"], 2)
      put("ClockTrading", c["trading"], 2)
    else:
      c = rr.clocks(x[x["T"] * 365 <= rr.SHORT], "power")
      put(f"Weekend{KEY[ds]}", 100 * c["change"])


def single_stocks(root, path, save):
  """The paragraph on single stocks: the published test, which gives every
  rule the hidden expiry's own volatility at the money, and the complete rule
  (5.5)."""
  x = pd.read_parquet(root / "stocks-2" / "errors.parquet")
  g = pd.read_parquet(root / "stocks-2" / "gaps.parquet")
  over = g[g.reach > 24]
  assert set(over.fit) <= {"cvi"}
  assert (over.g_rays > -1e-9).all()
  assert over.reach_quoted.max() < 24  # far beyond the quotes
  notes.append(
    "stocks over 24: largest value on quoted rays "
    f"{over.reach_quoted.max():.2f}"
  )
  put("StockPairs", (g.fit == "cvi").sum())
  put("StockOver", len(over))
  x = x[x.fit == "lscw"]
  put("StockAnn", x.announcement.nunique())
  put("StockNames", x.symbol.nunique())
  for w, d, name in (
    ("before", "next", "BeforeNext"),
    ("before", "ends", "BeforeEnds"),
    ("ordinary", "next", "OrdinaryNext"),
    ("ordinary", "ends", "OrdinaryEnds"),
  ):
    t = x[(x.window == w) & (x.design == d)]
    c = st.compare(t)
    assert c["change"] < 0
    pct(f"{name}", c["change"])
    rest = st.compare(t[t.symbol != "TSLA"])
    pct(f"{name}Rest", rest["change"])
    e = {
      r: st.daily(t[t.rule.isin([r, rr.RULE])])
      for r in ("rays-variance", "normal", "quantiles")
    }
    day = st.daily(t)
    gain = (day["strike"] - day["rays"]).dropna()
    tesla = gain.index.get_level_values("announcement").str.startswith("TSLA")
    pct(f"{name}Tesla", gain[tesla].sum() / gain.sum())
    if w == "before":
      other = [day[r].mean() / day["rays"].mean() - 1 for r in e]
      assert max(other) < 0
      notes.append(
        f"stocks {name}: other rules that exclude arbitrage, from rays: "
        + ", ".join(f"{r} {100 * v:+.1f}%" for r, v in zip(e, other))
      )
      numbers.setdefault("_other", []).extend(other)
  other = numbers.pop("_other")
  span("BeforeOther", other)

  def closes(w):
    return len(
      x[(x.window == w) & (x.design == "next")].drop_duplicates(
        ["announcement", "day"]
      )
    )

  put("StockBefore", closes("before"))
  put("StockOrdinary", closes("ordinary"))
  f = pd.read_csv(path)
  notes.append(
    f"stocks, levels at the money: {path.relative_to(path.parents[2])}"
  )
  f = f[f.fit == "lscw"].set_index(["window", "design", "level"])
  new = path.parent == root / "stocks-2"
  for w, d, name in (
    ("before", "next", "BeforeNext"),
    ("before", "ends", "BeforeEnds"),
    ("ordinary", "next", "OrdinaryNext"),
    ("ordinary", "ends", "OrdinaryEnds"),
  ):
    for level, kind in (("usual", "Complete"), ("linear", "Linear")):
      c = f.loc[(w, d, level)]
      put(f"{kind}{name}", 100 * c.change, 0, not new)
      put(f"{kind}{name}Low", 100 * c.change_lo95, 0, not new, sign=True)
      put(f"{kind}{name}High", 100 * c.change_hi95, 0, not new, sign=True)
    c = f.loc[(w, d, "usual")]
    put(f"{name}Usual", c.base, 3, not new)
    put(f"{name}Rays", c.rays, 3, not new)
  c = f.loc[("before", "ends", "usual")]
  put("EventTimes", c.rays / c.base, 1, not new)
  lines = []
  for w, d, a, b in (
    ("before", "next", "Before results", "second expiry hidden"),
    ("before", "ends", "", "first and last kept"),
    ("ordinary", "next", "Ordinary days", "second expiry hidden"),
    ("ordinary", "ends", "", "first and last kept"),
  ):
    r = {v: f.loc[(w, d, v)] for v in ("linear", "power", "own", "usual")}

    def sg(v):
      return (
        f"{100 * v:+.0f}".replace("+0", "0").replace("-0", "0")
        if round(100 * v) == 0
        else f"{100 * v:+.0f}"
      )

    def ch(c):
      return f"${sg(c.change)}$ [${sg(c.change_lo95)}$, ${sg(c.change_hi95)}$]"

    xs = [
      f"{r[v][c]:.3f}"
      for v in ("linear", "power", "own")
      for c in ("base", "rays")
    ]
    lines.append(
      " & ".join(
        [
          a,
          b,
          *(pend(v, not new) for v in (*xs, ch(r["linear"]), ch(r["usual"]))),
        ]
      )
      + r"\\"
    )
  save("stocks-levels", lines)


def near(root):
  """5.1: hidden expiries of SPX beyond two weeks and within a day of a kept
  one, and the change from the usual rule without them."""
  share = {}
  for ds in ("spx-2023-24", "spx-2026"):
    x = load(root, ds)[0]
    x = x[x.beyond]
    x = x.assign(
      close=365 * np.minimum(x["T"] - x["T0"], x["T1"] - x["T"]) < 1.01
    )
    one = x.drop_duplicates(["snapshot", "design", "e"])
    for d, v in one.groupby("design").close.mean().items():
      share.setdefault(d, []).append(v)
    for d in SPARSE:
      a, b = (
        rr.compare(y[y.design == d], value="power", against="err")["change"]
        for y in (x, x[~x.close])
      )
      notes.append(
        f"without expiries within a day of a kept one: {ds} {d} "
        f"{a:+.3f} -> {b:+.3f}"
      )
      assert abs(a - b) < 0.02
  notes.append(f"hidden expiries within a day of a kept one: {share}")
  pct("NearFull", np.mean(share["one-out"]))
  for d in SPARSE:
    pct(f"Near{CH[d]}", np.mean(share[d]))


def middle(folder):
  """5.1: the same comparison by the distance to the mid, SPX in 2026."""
  c = [
    "snapshot",
    "day",
    "clock",
    "design",
    "fit",
    "T",
    "rule",
    "n",
    "mid_err",
    "mid_power",
  ]
  p = folder / "rules-spx-2026" / "errors.parquet"
  x = pq.read_table(
    p, columns=c, filters=[("fit", "=", "lscw"), ("clock", "=", "trading")]
  ).to_pandas()
  x = x[x["T"] * 365 > rr.SHORT]
  for d in SPARSE:
    v = rr.compare(x[x.design == d], value="mid_power", against="mid_err")
    pct(f"Mid{CH[d]}", v["change"], pending=True)


def products(root):
  """Section 6 and 5.1: rules_money.py on the S&P 500 in 2026."""
  t = pd.read_csv(root / "rules-money-spx-2026.csv").set_index(
    ["design", "product", "z"]
  )
  put("HalfSpread", t.loc[("thin-0.4", "forward", 0), "half"], 1)
  put("SwapHalf", t.loc[("thin-0.4", "variance", 0), "half"], 2)
  put("Swap", t.loc[("thin-0.4", "variance", 0), "size"], 2)
  put("LocalBelow", t.loc[("thin-0.4", "local", -2), "size"], 1)
  put("LocalAbove", t.loc[("thin-0.4", "local", 2), "size"], 1)


FULL = (
  ("rays", "$V$ & $k/V$"),
  ("rays-variance", "$V^2$ & $k/V$"),
  ("normal", "normal volatility & $(K-F)/B$"),
  ("quantiles", "strikes & probability"),
  ("diffusion", r"\multicolumn{2}{@{}l}{local volatility constant in time}"),
  ("implicit", r"\multicolumn{2}{@{}l}{one implicit step}"),
  ("bass", r"\multicolumn{2}{@{}l}{Bass construction}"),
  ("blend", "call prices & $k$"),
  None,
  ("usual", "$V^2$, linear in time & $k$"),
  ("strike", "$V^2$ & $k$"),
  ("d1", "$V$ & $d_1$"),
  ("d2", "$V$ & $d_2$"),
  ("shape", "$V^2/V(0)^2$ & $k/V(0)$"),
  ("rays-log", r"$\log V$ & $k/V$"),
)


def full_chains(root, save):
  """Supplement: all rules on the full chains, one row for each rule."""
  far = pd.read_csv(root / "rules-report" / "power_far.csv")
  far = far[far.design == "one-out"].set_index("data").loc[list(DATA)]
  save(
    "rules-full",
    [
      r"\addlinespace"
      if rule is None
      else " & ".join([rule[1], *(f"{x:.3f}" for x in far[rule[0]])]) + r"\\"
      for rule in FULL
    ],
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("results", type=Path)
  p.add_argument("--out", type=Path, default=PAPER)
  p.add_argument("--white", type=Path)
  p.add_argument("--extra", type=Path)
  args = p.parse_args()
  root = args.results
  args.extra = args.extra or root
  m = {ds: market(root, ds, args) for ds in DATA}
  tables = args.out / "tables"
  tables.mkdir(parents=True, exist_ok=True)

  def save(name, lines):
    (tables / f"{name}.tex").write_text("\n".join(lines) + "\n")

  samples(m, save)
  comparisons(m, save)
  violations(root, m, save)
  maturities(root, m, save)
  surfaces(m, save)
  intervals(m, args, save)
  local(root, m, save)
  near(root)
  middle(
    root
    if WHITE in m["spx-2026"]["err"] and not m["spx-2026"]["white pending"]
    else args.extra
  )
  levels = root / "stocks-2" / "levels.csv"
  single_stocks(
    root,
    levels if levels.exists() else args.extra / "stocks" / "levels.csv",
    save,
  )
  products(root)
  full_chains(root, save)
  head = [
    "% Written by make_numbers.py from " + root.name + ". Do not edit.",
    *(f"% provisional: {n}" for n in notes),
  ]
  lines = [rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in numbers.items()]
  (args.out / "numbers.tex").write_text("\n".join(head + lines) + "\n")
  print("\n".join(notes))
  for k, v in numbers.items():
    print(f"{k} = {v}")


if __name__ == "__main__":
  main()
