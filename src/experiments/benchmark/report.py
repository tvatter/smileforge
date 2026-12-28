"""Tables of the note's numerical evidence, from the runs of the benchmark.

`report` reads the runs of each data set (run.py), its times (timing.py), its
moves (stability.py) and its thin markets (thin.py), and writes CSV files, the
same tables in RESULTS.md and the rows of the note's tables, note_tables.tex.
For each data set:

- stage_accuracy: per fit and stage (stages.STAGES), the error at held-out
  quotes over all designs, by design and by maturity class. The error is the
  mean distance outside the spread in half-spreads, per snapshot, then
  averaged over snapshots; on synthetic markets, the root of the mean squared
  error of the implied volatility, in basis points. All fits are scored at
  the same held-out expiries: those that every one of them prices, which a
  refused fit does not. Within these, a stage leaves out the quotes where a
  slice has no positive variance (unpriced). Then the number of fits, and of
  those whose slices the certificate accepts (certified);
- left_out: the held-out quotes of each design at which no fit is scored;
- paired: each fit less LSCW after the steps, by design: the mean difference
  per snapshot, with a 95% percentile interval from BOOT resamples of whole
  ISO weeks (of markets, on synthetic data);
- audit: the audit (audit.py) of the fits to all quotes before the steps; but
  local_above4_pct, bound, cells and exact_cells are of the certified
  surfaces, and misfit and inside, how close a surface is to the quotes
  (run.misfit), of both, each a mean over snapshots. There is no report if a
  certified surface has a violation or a strike without a local volatility,
  and no note_tables.tex if a fit to all quotes is refused;
- slices: stage_accuracy of the four fits and of the same ones repaired from
  their slices alone (models.slices), if they were run, on the quotes that
  all of them price, and slices_audit, their audit;
- steps: the median time of each step in the run, under its parallel load;
- refused: the refused fits, with the check that refused them.

timing, stability and thin have one table for all data sets.

`settings` is the rule that chooses the settings of the fits, on development
data.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .__main__ import SIZES
from .run import DESIGNS, STEPS
from .stages import STAGES

DATASETS = ("synthetic", "btc-test", "spx-test", "btc-2022-24", "spx-2026")
# The fits, with their names in the note.
FITS = {x: x for x in ("P-splines", "CVI", "CVI-optimized", "LSCW")}
FITS["CVI-optimized"] = "CVI, optimized"
MATURITY = [0, 7, 30, 90, 365, np.inf]
MLABEL = ["<7d", "7-30d", "30-90d", "90d-1y", ">1y"]
BOOT, SEED = 2000, 0
THIN = 5  # the thin markets (thin.KEPT) of the rule and of the note
TIE = 0.01  # settings this close are as good (settings)


def load(results, dataset, *specs):
  """The tables of a data set's runs (run.py): fits, errors and audits."""

  def read(name):
    dirs = [Path(results) / f"{dataset}-{spec}" for spec in specs]
    files = [p for d in dirs for p in sorted(d.glob(f"*.{name}.parquet"))]
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

  return SimpleNamespace(**{x: read(x) for x in ("fits", "errors", "audits")})


def synthetic(x):
  return x.snapshot.iloc[0].startswith("syn/")


def ordered(models):
  """The models once each, those of the note first."""
  have = list(dict.fromkeys(models))
  return [m for m in FITS if m in have] + [m for m in have if m not in FITS]


def level(x, *by):
  """The error per model and stage, and per level of `by`."""
  by = ["model", "stage", *by]
  if synthetic(x):
    g = x.groupby(by)[["error", "priced"]].sum()
    return np.sqrt(g.error / g.priced)
  g = x.groupby([*by, "snapshot"])[["error", "priced"]].sum()
  return (g.error / g.priced).groupby(by).mean()


def stage_accuracy(x, f):
  days = pd.cut(x["T"] * 365, MATURITY, labels=MLABEL, right=False)
  out = pd.DataFrame({"all": level(x)})
  out = out.join(level(x, "split").unstack())
  out = out.join(level(x.assign(days=days.astype(str)), "days").unstack())
  out = out.reindex(
    pd.MultiIndex.from_product([ordered(f.model), STAGES]),
    columns=["all", *DESIGNS[1:], *MLABEL],
  ).rename_axis(["model", "stage"])
  g = x.groupby(["model", "stage"])[["quotes", "priced"]].sum()
  out["quotes"], out["unpriced"] = g.quotes, g.quotes - g.priced
  g = f[["fitted_check", "refused"]].eq("").groupby(f.model)
  out = out.join(g.size().rename("fits"), on="model")
  n = g.sum().set_axis(["fit", "repair"], axis=1)
  out["certified"] = n.assign(final=n["repair"]).stack()
  return out


def strata(x):
  """Synthetic markets, after the steps: the error at strikes and wings by
  truth and by mode of the quotes."""
  x = x[(x.stage == "final") & x.split.isin(["strike_block", "wing"])]
  part = x.snapshot.str.split("/", expand=True)
  truth, mode = (level(x.assign(by=part[i]), "by").unstack() for i in (1, 2))
  return truth.join(mode).droplevel("stage").reindex(ordered(x.model))


def day(snapshots):
  text = pd.Series(snapshots).str.extract(r"_(\d{8})T")[0]
  return pd.to_datetime(text, format="%Y%m%d")


def iso_week(snapshots):
  return day(snapshots).dt.strftime("%G-%V").to_numpy()


def block_ci(diff, blocks, n=BOOT, seed=SEED):
  """Mean and 95% percentile interval, resampling whole blocks (ISO weeks,
  or markets) with replacement from a generator seeded with seed."""
  rng = np.random.default_rng(seed)
  df = pd.DataFrame(dict(d=diff, b=blocks)).dropna()
  groups = [g.d.to_numpy() for _, g in df.groupby("b")]
  if len(groups) < 2:
    return df.d.mean(), np.nan, np.nan
  stats = [
    np.concatenate(
      [groups[i] for i in rng.integers(0, len(groups), len(groups))]
    ).mean()
    for _ in range(n)
  ]
  return df.d.mean(), *np.percentile(stats, [2.5, 97.5])


HELD = ["snapshot", "split", "fold", "e"]  # a held-out expiry


def shared(x):
  """The errors at the held-out expiries that every model prices after its
  steps."""
  n = x[(x.stage == "final") & (x.priced > 0)].groupby(HELD).size()
  every = n.index[n == x.model.nunique()]
  return x[pd.MultiIndex.from_frame(x[HELD]).isin(every)]


def left_out(f, x):
  """The held-out quotes of each design, and those at which no fit is scored
  (left_out): where a fit was refused (refused), and where one has no price.
  The shares are in percent. x holds the shared errors."""
  fold = ["snapshot", "split", "fold"]
  g = f[f.split != "full"].groupby(fold)
  t = pd.DataFrame({"quotes": g.quotes.first()})
  t["refused"] = t.quotes * g.refused.agg(lambda check: check.ne("").any())
  kept = x[x.stage == "final"].drop_duplicates(HELD).groupby(fold).quotes.sum()
  t["left_out"] = t.quotes.sub(kept, fill_value=0)
  t = t.groupby("split").sum().reindex(DESIGNS[1:]).dropna()
  t.loc["all"] = t.sum()
  share = 100 * t[["refused", "left_out"]].div(t.quotes, axis=0)
  return t.join(share.add_suffix("_pct"))


def after(x):
  """The errors after the steps, a column per model, NaN where it does not
  price, and the quotes: a row per held-out expiry."""
  x = x[(x.stage == "final") & (x.priced > 0)]
  e = x.pivot(index=HELD, columns="model", values="error")
  return e, x.groupby(HELD).quotes.first()


def per_snapshot(e, n):
  """The mean error of each column of e in each snapshot, over the quotes n of
  the expiries that it prices."""
  n = e.notna().mul(n.loc[e.index], axis=0)
  return e.groupby("snapshot").sum() / n.groupby("snapshot").sum()


def paired(x, base="LSCW"):
  e, n = after(x)
  rows = {}
  for m in ordered(e.columns.drop(base)):
    for design, g in [("all", e), *e.groupby("split")]:
      s = per_snapshot(g, n)
      s, week = (
        (np.sqrt(s), s.index) if synthetic(x) else (s, iso_week(s.index))
      )
      rows[m, design] = block_ci((s[m] - s[base]).to_numpy(), week)
  return pd.DataFrame(rows, ["diff", "lo95", "hi95"]).T.rename_axis(
    ["model", "design"]
  )


def steps(f, base="LSCW"):
  """The median ms of each step over the fits that take it, of the total, and
  of CVI's solver, a part of its fit; the mean and the 95th percentile of the
  total; and slower_pct, the share of snapshots on which the total of `base`
  is longer (medians of the fits of a snapshot, which run gives one of, to all
  quotes). Without the refused fits."""
  f = f[f.refused == ""]
  g = f.groupby("model")
  out = g[[*STEPS, "ms", "solve_ms"]].median()
  out.columns = [*(s.removesuffix("_ms") for s in STEPS), "total", "cvi_solve"]
  out = out.assign(mean_total=g.ms.mean(), p95_total=g.ms.quantile(0.95))
  full = f[f.split == "full"] if "split" in f else f
  ms = full.groupby(["snapshot", "model"]).ms.median().unstack()
  if base in ms:
    both = ms.sub(ms[base], axis=0).dropna()
    out["slower_pct"] = 100 * (both < 0).mean()
  return out.assign(fits=g.size()).reindex(ordered(f.model))


def moves(t):
  """The mean moves (stability.py) over the snapshots where every model has
  one, and the refused fits."""
  whole = t.groupby("snapshot")["all"].transform(lambda x: x.notna().all())
  g = t[whole].groupby("model")
  out = g[["all", "wing"]].mean().assign(snapshots=g.size())
  return out.join(t.groupby("model").failed.sum()).reindex(ordered(t.model))


def thinned(t):
  """Thin markets (thin.py), over the snapshots where no fit is refused: the
  mean error per snapshot, and the share of slices with several peaks (%)."""
  ok = t.refused.eq("").groupby([t.snapshot, t.kept]).transform("all")
  g = t[ok].groupby(["kept", "model"], sort=False)
  out = g[["error"]].mean()
  out["peaked_pct"] = 100 * g.peaked.sum() / g.slices.sum()
  out["snapshots"] = g.size()
  return out.join(
    t.groupby(["kept", "model"]).refused.agg(lambda x: x.ne("").sum())
  )


def audits(a, f):
  full = f[f.split == "full"]
  bad = a[(a.stage == "final") & (a.flagged | (a.local > 0))]
  if len(bad):
    raise SystemExit(f"Violations of certified surfaces:\n{bad.to_string()}")
  raw, done = (a[a.stage == s].groupby("model") for s in ("fit", "final"))
  check = full.groupby("model").fitted_check
  out = dict(
    surfaces=raw.size(),
    refused=full.refused.ne("").groupby(full.model).sum(),
    flagged=raw.flagged.sum(),
    cert_rejected=check.agg(lambda c: c.fillna("").ne("").sum()),
    local_surfaces=raw.local.agg(lambda n: (n > 0).sum()),
    local_pct=100 * raw.local.sum() / raw.strikes.sum(),
    local_above4_pct=100 * done.above4.sum() / done.gaps.sum(),
  )
  for c in ("misfit", "inside"):
    out[f"{c}_fit"], out[f"{c}_final"] = raw[c].mean(), done[c].mean()
  for name, c in (("conv", "butterfly"), ("cal", "inversion")):
    for s in ("", "_quoted"):
      ratio = raw[c + s]
      out[f"{name}_over_cost{s}_max"] = ratio.max()
      out[f"{name}_over_cost{s}_surfaces"] = ratio.agg(lambda v: (v > 1).sum())
  out["bound"] = done.bound.max()
  out["cells"], out["exact_cells"] = done.cells.sum(), done.exact_cells.sum()
  return pd.DataFrame(out).reindex(ordered(a.model))


def settings(results):
  """The rule. A candidate (models.tuning) has three errors after the steps:
  at the held-out wings of SPX, and at the held-out wings and strikes of BTC
  and ETH, each a mean per snapshot, then over snapshots. An error is divided
  by the smallest among the candidates of the same fit, and the smallest of
  the largest ratios wins. Candidates within TIE of it are as good: among
  them, the one with the fewest slices of several peaks in thin markets
  (thin.py, THIN quotes per expiry; the two shares of SPX and of BTC and ETH
  added) is chosen, the first one if several are level. A held-out expiry that
  a candidate does not price, because its fit was refused, counts with the
  largest error of the others on it, so that a refusal never helps.

  Next to it, to see that nothing else is lost, for SPX and for BTC and ETH
  (crypto): the error in thin markets (bp) and the slices with several peaks
  (%); the error at hidden expiries, its mean daily difference to the first
  candidate and the standard error of this mean; the share of the fits that
  certify before and after the steps; the median time of the steps in the run
  (ms); and the most repair steps of a fit."""
  runs = {m: load(results, f"{m}-dev", "tuning") for m in ("spx", "crypto")}
  for m, r in runs.items():
    x = pd.read_parquet(results / "thin" / f"{m}-dev-tuning.parquet")
    r.thin = x[x.kept == THIN]
  names = pd.Series(runs["spx"].fits.model.unique())
  fits = names.groupby(names.str.split("/").str[0], sort=False)
  return pd.concat([choose(runs, list(g)) for _, g in fits])


def choose(runs, names):
  """The rule on the candidates of one fit."""

  def errors(market, design):
    x = runs[market].errors
    e, n = after(x[(x.split == design) & x.model.isin(names)])
    return e.reindex(columns=names), n

  t = pd.DataFrame(index=pd.Index(names, name="candidate"))
  for market, design in (
    ("spx", "wing"),
    ("crypto", "wing"),
    ("crypto", "strike_block"),
  ):
    e, n = errors(market, design)
    e = e.where(e.notna(), e.max(axis=1), axis=0)
    t[f"{market}_{design}"] = per_snapshot(e, n).mean()
  t["worst_ratio"] = (t / t.min()).max(axis=1)
  t["chosen"] = False
  for market, run in runs.items():
    x = run.thin[run.thin.model.isin(names)]
    e = x.pivot(index="snapshot", columns="model", values="error")
    t[f"{market}_thin"] = e.where(e.notna(), e.max(axis=1), axis=0).mean()
    g = x.groupby("model")[["peaked", "slices"]].sum()
    t[f"{market}_peaked_pct"] = 100 * g.peaked / g.slices
    e, n = errors(market, "expiry")
    t[f"{market}_expiry"] = per_snapshot(e, n).mean()
    d = per_snapshot(e.sub(e[names[0]], axis=0), n)
    d = d.groupby(day(d.index).to_numpy()).mean()
    t[f"{market}_expiry_diff"], t[f"{market}_expiry_se"] = d.mean(), d.sem()
    f = run.fits
    ok = 100 * f[["fitted_check", "refused"]].eq("").groupby(f.model).mean()
    t[f"{market}_before"], t[f"{market}_after"] = ok.fitted_check, ok.refused
    ms = f[list(STEPS[1:])].sum(axis=1).groupby(f.model)
    t[f"{market}_steps_ms"] = ms.median()
    t[f"{market}_repairs"] = f.groupby("model").repairs.max()
  good = t[t.worst_ratio <= (1 + TIE) * t.worst_ratio.min()]
  t.loc[(good.spx_peaked_pct + good.crypto_peaked_pct).idxmin(), "chosen"] = (
    True
  )
  return t


def cells(values, show, best=None):
  """A column of a table of the note: `show` of each value, "--" for none. The
  best one (min or max) is in bold, with all that show the same number, unless
  every value does."""
  text = ["--" if np.isnan(v) else show(v) for v in values]
  if best:
    top = best((float(x) for x in text if x != "--"), default=None)
    bold = [x != "--" and float(x) == top for x in text]
    if not all(bold):
      text = [rf"\textbf{{{x}}}" if b else x for x, b in zip(text, bold)]
  return text


def milliseconds(v):
  return f"{v:.1f}" if v < 9.95 else f"{v:.0f}"


def two_digits(v):
  if v < 0.01:
    return "$<$0.01" if v else "0"
  v = float(f"{v:.1e}")
  return f"{v:.{max(1 - int(np.floor(np.log10(v))), 0)}f}"


def rows(first, *columns):
  return "\n".join(" & ".join(r) + r" \\" for r in zip(first, *columns))


def note_tables(tables, thin=None):
  """The rows of the note's tables, from the stage_accuracy, the timing and
  the audit of each data set, and from the thin markets of those that have
  them (a column of errors and one of peaks for each). It stops if a fit to
  all quotes was refused: the audits then cover fewer surfaces of it."""
  errors, times, counts = [], [], []
  for dataset, (acc, time, aud) in tables.items():
    name = dataset.split("-")[0]
    name = "Synthetic" if name == "synthetic" else name.upper()
    stages = [acc.xs(s, level="stage").reindex(FITS) for s in ("fit", "final")]
    columns = []
    for c in DESIGNS[1:]:
      digits = 4 if (name, c) == ("SPX", "strike_block") else 3
      show = f"{{:.{0 if name == 'Synthetic' else digits}f}}".format
      columns += [cells(x[c], show, min) for x in stages]
    share = [100 * x.certified / x.fits for x in stages]
    columns += [cells(x, "{:.1f}".format, max) for x in share]
    first = [
      f"{'' if i else name + ' '}& {x}" for i, x in enumerate(FITS.values())
    ]
    errors.append(rows(first, *columns))
    head = rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{name}}}}} \\"
    columns = [s.removesuffix("_ms") for s in STEPS]
    columns = [columns[0], "cvi_solve", *columns[1:], "total", "p95_total"]
    time = time.reindex(index=FITS, columns=columns)
    # A certificate that rejects is quick: no best one before the repair. And
    # only CVI has a solver.
    plain = "certify_fitted", "cvi_solve"
    columns = [
      cells(time[c], milliseconds, None if c in plain else min) for c in columns
    ]
    times.append(f"{head}\n{rows(FITS.values(), *columns)}")
    aud = aud.reindex(FITS)
    if aud.refused.any():
      raise SystemExit(f"{name}: a fit to all quotes was refused")
    text = f"{name}, {aud.surfaces.max():.0f} surfaces"
    head = rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{text}}}}} \\"
    columns = [
      cells(aud[c], "{:.0f}".format)
      for c in ("flagged", "cert_rejected", "local_surfaces")
    ]
    cost = aud[["conv_over_cost_max", "cal_over_cost_max"]].max(axis=1)
    columns.append(cells(cost, two_digits))
    counts.append(f"{head}\n{rows(FITS.values(), *columns)}")
  few = []
  for x in (thin or {}).values():
    x = x.loc[THIN].reindex(FITS)
    show = "{:.0f}".format, "{:.1f}".format
    few += [cells(x[c], f, min) for c, f in zip(("error", "peaked_pct"), show)]
  return "\n".join(
    f"% {table}\n" + "\n\\addlinespace\n".join(parts) + "\n"
    for table, parts in (
      ("tab:results", errors),
      ("tab:time", times),
      ("tab:audit", counts),
      ("tab:thin", [rows(FITS.values(), *few)] if few else []),
    )
  )


def fmt(df, digits=4):
  def cell(v):
    if isinstance(v, float) and np.isfinite(v):
      return str(int(v)) if v.is_integer() else f"{v:.{digits}g}"
    return v

  return df.map(cell).to_markdown()


def report(results, datasets=()):
  out = results / "report"
  out.mkdir(parents=True, exist_ok=True)
  (out / "note_tables.tex").unlink(missing_ok=True)
  md = ["# Benchmark evidence (`python -m experiments.benchmark report`)\n"]
  tables, others = {}, dict(timing={}, stability={}, thin={})

  def put(name, x):
    x.to_csv(out / f"{name}.csv")
    md.append(f"## {name}\n\n{fmt(x.reset_index())}\n")

  for ds in datasets or DATASETS:
    if not (results / f"{ds}-default").is_dir():
      print(f"{ds}: no run")
      continue
    r = load(results, ds, "default", "squared")
    f, x = r.fits, shared(r.errors)
    lost = left_out(f, x)
    refused = f[f.refused != ""].set_index("model")
    most = f.groupby("model").repairs.max().reindex(ordered(f.model))
    text = (
      f"{ds}: {f.snapshot.nunique()} of {SIZES[ds]} snapshots, "
      f"{len(refused)} of {len(f)} fits refused, "
      f"{lost.left_out_pct['all']:.2f}% of the held-out quotes left out, "
      f"{lost.refused_pct['all']:.2f}% by a refused fit; most repair steps: "
      + ", ".join(f"{m} {n:.0f}" for m, n in most.items())
    )
    print(text)
    md.append(text + "\n")
    acc, aud = stage_accuracy(x, f), audits(r.audits, f)
    put(f"{ds}_stage_accuracy", acc)
    put(f"{ds}_left_out", lost)
    put(f"{ds}_paired", paired(x))
    put(f"{ds}_audit", aud)
    put(f"{ds}_steps", steps(f))
    put(f"{ds}_refused", refused[["snapshot", "split", "fold", "refused"]])
    if synthetic(x):
      put(f"{ds}_strata", strata(x))
    if (results / f"{ds}-slices").is_dir():
      r = load(results, ds, "default", "slices")
      put(f"{ds}_slices", stage_accuracy(shared(r.errors), r.fits))
      put(f"{ds}_slices_audit", audits(r.audits, r.fits))
    for name, table in (
      ("timing", steps),
      ("stability", moves),
      ("thin", thinned),
    ):
      path = results / name / f"{ds}.parquet"
      if path.exists():
        others[name][ds] = table(pd.read_parquet(path))
    if (x.split == "expiry").any():
      tables[ds] = acc, others["timing"].get(ds, pd.DataFrame()), aud
  for name, x in others.items():
    if x:
      put(name, pd.concat(x, names=["dataset"]))
  (out / "RESULTS.md").write_text("\n".join(md))
  (out / "note_tables.tex").write_text(note_tables(tables, others["thin"]))
  print(f"wrote {out}")
