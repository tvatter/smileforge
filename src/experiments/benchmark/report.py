"""Tables of the note's numerical evidence, from the benchmark's results.

A run of data set D is a directory $SMILEFORGE_DATA/results/D or
results/D-* (`run D` names it D-SPEC); the report pools the runs of D,
keeps the snapshots of D, refuses a (snapshot, split, fold, model) that
appears twice, and writes one CSV per table and RESULTS.md into the report
directory (default $SMILEFORGE_DATA/results/report), never into the
repository. For each data set (synthetic, btc-test and spx-test by
default):

- accuracy by design and over all designs: per-snapshot mean distance
  outside the spread over the held-out quotes that a model prices, averaged
  over snapshots, and the share of all held-out quotes priced inside the
  spread (a quote not priced counts as outside); on synthetic markets the
  pooled truth IV RMSE instead of the distance (tables tab:results and
  tab:maturity of the note, by maturity class);
- paired differences against smileforge, and against CVI when the runs
  have it, on the held-out quotes that both price: the mean over
  snapshots of the per-snapshot difference in mean distance, with a 95%
  percentile interval from BOOT resamples of whole ISO weeks; on
  synthetic markets, per-market differences in truth RMSE resampled by
  market. Every interval uses the same seeded generator
  (SEED), so the numbers are reproducible;
- failures, coverage and the external audit of the fits to all quotes;
- per model, whether its slices as fitted certify, the repairs, and the
  median fit time of the run (under its parallel load);
- the gaps where smileforge (or CVI+ops) keeps no inserted slice.

With results/timing.json (`timing`), also the single-core times (table
tab:time, with the fit / repair / certify split of the certified arms)
and the cost of certifying the published surface; with
results/cvi-diagnosis (`diagnose`), where the audit flags CVI and LSCW as
fitted, how large the violations are, and whether the wings satisfy the
wing lemma (paragraph Audit of the note).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import MLABEL

DATASETS = ("synthetic", "btc-test", "spx-test")
BASE = "smileforge"
ORDER = ["smileforge", "CVI", "CVI+ops", "CVI-fine"]
DESIGNS = ["strike_block", "wing", "expiry"]
CHECKS = ["bounds", "slope", "convexity", "calendar"]
BOOT, SEED = 2000, 0
COLS = ["snapshot", "split", "fold", "model", "e", "k", "maturity", "dist"]
COLS += ["inside", "pred_iv"]


def run_dirs(results, dataset):
  return sorted(
    d
    for d in Path(results).iterdir()
    if d.is_dir() and (d.name == dataset or d.name.startswith(dataset + "-"))
  )


def load(results, dataset):
  """Held-out targets and fits of the data set's snapshots, from its runs."""
  from .__main__ import keys

  want = set(keys(dataset))
  dirs = run_dirs(results, dataset)
  fits = [pd.read_parquet(p) for d in dirs for p in sorted(d.glob("*.fits*"))]
  f = pd.concat([x for x in fits if len(x)], ignore_index=True)
  f = f[f.snapshot.isin(want)].reset_index(drop=True)
  dup = f.duplicated(["snapshot", "split", "fold", "model"], keep=False)
  if dup.any():
    raise SystemExit(
      f"{dataset}: fits appear twice in {[d.name for d in dirs]}:\n"
      f"{f[dup][['snapshot', 'split', 'fold', 'model']].head()}"
    )
  cats = dict(
    snapshot=sorted(want),
    split=["full", *DESIGNS],
    model=sorted(f.model.unique()),
    maturity=MLABEL,
  )
  cols = COLS + (["true_iv"] if dataset == "synthetic" else [])
  t = []
  for d in dirs:
    for p in sorted(d.glob("*.targets*")):
      x = pd.read_parquet(p, columns=cols)
      x = x[x.snapshot.isin(want) & (x.split != "full")]
      if len(x):
        t.append(x.astype({c: pd.CategoricalDtype(v) for c, v in cats.items()}))
  t = pd.concat(t, ignore_index=True)
  # Rows of one (snapshot, split, fold) come in the same order for every
  # model, so their position pairs the models' predictions of one quote.
  t["i"] = t.groupby(
    ["snapshot", "split", "fold", "model"], observed=True
  ).cumcount()
  if "true_iv" in t:
    t["se"] = (1e4 * (t.pred_iv - t.true_iv)) ** 2
  return t, f


def models_in(x):
  have = set(x.model.astype(str).unique()) if len(x) else set()
  return [m for m in ORDER if m in have] + sorted(have - set(ORDER))


def snap_mean(t, by=()):
  """Per-snapshot mean distance over priced quotes, averaged over
  snapshots, per model (and per level of by)."""
  g = t.groupby(["model", *by, "snapshot"], observed=True).dist.mean()
  return g.groupby(["model", *by], observed=True).mean()


def rmse(t, by=()):
  return np.sqrt(t.groupby(["model", *by], observed=True).se.mean())


def accuracy(t):
  """Table tab:results: one row per model."""
  syn = "se" in t
  level = rmse if syn else snap_mean
  out = pd.DataFrame({"all": level(t)})
  out = out.join(level(t, ("split",)).unstack("split")[DESIGNS])
  g = t.groupby("model", observed=True)
  out["inside_pct"] = 100 * g.inside.mean()
  out["unpriced"] = g.pred_iv.apply(lambda x: int((~np.isfinite(x)).sum()))
  out["quotes"] = g.size()
  return out.reindex(models_in(t))


def by_maturity(t):
  level = rmse if "se" in t else snap_mean
  out = level(t, ("maturity",)).unstack("maturity")
  return out.reindex(index=models_in(t), columns=MLABEL)


def iso_week(snapshots):
  day = pd.Series(snapshots).str.extract(r"_(\d{8})T")[0]
  return pd.to_datetime(day, format="%Y%m%d").dt.strftime("%G-%V").to_numpy()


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


def pairwise(t, m, base=BASE):
  """Rows of model m and base, one per quote that both price."""
  key = ["snapshot", "split", "fold", "i"]
  val = ["se"] if "se" in t else ["dist"]
  a, b = (
    t.loc[
      (t.model == x) & np.isfinite(t.pred_iv), [*key, "e", "maturity", *val]
    ]
    for x in (base, m)
  )
  j = a.merge(b, on=key, suffixes=("_b", "_m"))
  if not (j.e_b == j.e_m).all():
    raise ValueError(f"{m} and {base} rows do not pair")
  return j.rename(columns={"maturity_b": "maturity"})


def paired(t, base=BASE):
  """Each other model minus base on pairwise support, overall, by design
  and by maturity class."""
  syn = "se" in t
  rows = []
  for m in models_in(t):
    if m == base:
      continue
    j = pairwise(t, m, base)
    for by in (None, "split", "maturity"):
      for level, g in (
        [("all", j)] if by is None else j.groupby(by, observed=True)
      ):
        s = g.groupby("snapshot", observed=True)
        if syn:
          d = np.sqrt(s.se_m.mean()) - np.sqrt(s.se_b.mean())
          blocks = d.index.to_numpy()
        else:
          d = s.dist_m.mean() - s.dist_b.mean()
          blocks = iso_week(d.index)
        mean, lo, hi = block_ci(d.to_numpy(), blocks)
        rows.append(
          dict(
            model=m,
            stratum=by or "all",
            level=level,
            diff=mean,
            lo95=lo,
            hi95=hi,
            excludes_zero=bool(lo > 0 or hi < 0),
            snapshots=len(d),
            quotes=len(g),
          )
        )
  return pd.DataFrame(rows)


def synthetic_strata(t):
  """Pooled truth RMSE on strike blocks and wings by truth and quote mode."""
  sw = t[t.split.isin(["strike_block", "wing"])]
  part = sw.snapshot.astype(str).str.split("/")
  out = {}
  for i, by in ((1, "truth"), (2, "mode")):
    x = sw.assign(**{by: part.str[i]})
    out[by] = rmse(x, (by,)).unstack(by).reindex(models_in(t))
  return out


def status(f):
  return f.status.map(lambda s: json.loads(s) if isinstance(s, str) else {})


def audit(f):
  """Failures over all fits; external audit of the fits to all quotes."""
  rows = {}
  for m, g in f.groupby("model"):
    full = g[g.split == "full"]
    ok = full[full.ok.astype(bool)]
    n = ok[[f"audit_{c}_n" for c in CHECKS]]
    worst = ok[[f"audit_{c}_worst" for c in CHECKS]]
    audited = n.notna().all(axis=1)
    if "audit_error" in ok:
      audited &= ok.audit_error.isna()
    flagged = n.fillna(0).gt(0)
    r = dict(
      fits=len(g),
      failed=int((~g.ok.astype(bool)).sum()),
      full_fits=len(full),
      audited=int(audited.sum()),
      flagged=int(flagged.any(axis=1).sum()),
      worst=float(worst.max().max()),
    )
    for c in CHECKS:
      r[f"{c}_flagged"] = int(flagged[f"audit_{c}_n"].sum())
      r[f"{c}_worst"] = float(worst[f"audit_{c}_worst"].max())
    st = status(g)
    if any("converged" in s for s in st):
      r["not_converged"] = int(
        st.map(lambda s: s.get("converged") is False).sum()
      )
    rows[m] = r
  return pd.DataFrame(rows).T.reindex(models_in(f))


def certification(f):
  """Per model, over all its fits: failures and the median fit time of the
  run (fit_ms, under the run's parallel load, not one core, less the
  diagnostic that an arm runs after its method, as in timing); for the
  models that certify, also whether the slices as fitted certify
  (certified_first: CVI+ops's cvi_check is ""; smileforge repairs
  before any check), the fits whose fitted slices the repair moves
  (repaired: a repair step), the check that rejects the slices as fitted
  (rejected_*), the gaps whose inserted slices needed a repair
  (gaps_repaired), and the medians of the time split recorded in the
  status (f_ms: fit and inserted slices; r_ms: repairs; c_ms: exact
  checks; stages.record)."""
  rows = {}
  for m, g in f.groupby("model"):
    st = pd.DataFrame(list(status(g)), index=g.index)
    diag = st.diagnostic_ms.fillna(0) if "diagnostic_ms" in st else 0.0
    r = dict(
      fits=len(g),
      failed=int((~g.ok.astype(bool)).sum()),
      fit_ms=float((g.fit_ms - diag).median()),
    )
    if "cvi_check" in st:  # CVI+ops
      first = st.cvi_check.dropna()  # absent if CVI's own solve failed
      r["certified_first"] = int(first.eq("").sum())
      r["repaired"] = int(st.repairs.fillna(0).gt(0).sum())
    elif "repairs" in st:  # smileforge
      first = pd.Series([], dtype=str)
      r["repaired"] = int(st.repairs.fillna(0).gt(0).sum())
    else:
      rows[m] = r
      continue
    for c, n in first[first.ne("")].value_counts().items():
      r[f"rejected_{c.replace(' ', '_')}"] = int(n)
    if "refine_repaired" in st:
      r["gaps_repaired"] = int(st.refine_repaired.fillna(0).sum())
    for c in ("f_ms", "r_ms", "c_ms"):
      if c in st:
        r[c] = float(st[c].median())
    rows[m] = r
  return pd.DataFrame(rows).T.reindex(models_in(f))


def gaps(t, f):
  """Gaps between the fitted expiries of every smileforge fit, and those
  that keep no inserted slice (refine_rejected). A fit's expiries are those
  with a training quote: every quote of an expiry is a target of exactly
  one strike-block fold, which gives each expiry's quote count."""
  rows = []
  for m in models_in(f):
    g = f[f.model == m]
    rej = status(g).map(lambda s: s.get("refine_rejected"))
    if rej.isna().all() or m not in set(t.model.astype(str)):
      continue
    x = t[t.model == m]
    n_e = (
      x[x.split == "strike_block"]
      .groupby(["snapshot", "e"], observed=True)
      .size()
      .rename("n")
    )
    held = (
      x.groupby(["snapshot", "split", "fold", "e"], observed=True)
      .size()
      .rename("held")
      .reset_index()
      .merge(n_e.reset_index(), on=["snapshot", "e"])
    )
    lost = (
      held[held.held >= held.n]
      .groupby(["snapshot", "split", "fold"], observed=True)
      .size()
    )
    E = n_e.groupby("snapshot", observed=True).size()
    fitted = g.snapshot.map(E).to_numpy() - np.array(
      [
        lost.get(fit, 0)
        for fit in zip(g.snapshot, g.split, g.fold, strict=True)
      ]
    )
    d = pd.DataFrame(
      dict(split=g.split.to_numpy(), gaps=fitted - 1, none=rej.to_numpy())
    )
    for level, h in [("all fits", d), ("full fits", d[d.split == "full"])]:
      rows.append(
        dict(
          model=m,
          fits=level,
          gaps=int(h.gaps.sum()),
          without_slices=int(h.none.sum()),
          share_pct=100 * h.none.sum() / h.gaps.sum(),
        )
      )
  return pd.DataFrame(rows)


def data_summary(t, f, dataset):
  from .__main__ import keys

  base = t[t.model == models_in(t)[0]]
  E = (
    base[base.split == "strike_block"]
    .groupby("snapshot", observed=True)
    .e.nunique()
  )
  Q = (
    base[base.split == "strike_block"].groupby("snapshot", observed=True).size()
  )
  return dict(
    snapshots=int(f.snapshot.nunique()),
    expected=len(keys(dataset)),
    expiries_min=int(E.min()),
    expiries_max=int(E.max()),
    quotes_min=int(Q.min()),
    quotes_max=int(Q.max()),
    models=models_in(f),
  )


def stage_load(results, dataset):
  """Per-stage held-out targets (run.py's *.stages files) of the data
  set's snapshots, as load reads the targets; None without any."""
  from .__main__ import keys

  want = set(keys(dataset))
  cols = COLS + ["stage"] + (["true_iv"] if dataset == "synthetic" else [])
  x = [
    pd.read_parquet(p, columns=cols)
    for d in run_dirs(results, dataset)
    for p in sorted(d.glob("*.stages*"))
  ]
  x = [y[y.snapshot.isin(want) & (y.split != "full")] for y in x]
  x = [y for y in x if len(y)]
  if not x:
    return None
  t = pd.concat(x, ignore_index=True)
  t = t.astype(dict(maturity=pd.CategoricalDtype(MLABEL)))
  if "true_iv" in t:
    t["se"] = (1e4 * (t.pred_iv - t.true_iv)) ** 2
  return t


def stage_accuracy(ts, f):
  """Per model and stage (stages.SCORED): accuracy by design and by
  maturity class on the held-out quotes, as tab:results and tab:maturity,
  and the successful fits whose surface at that stage certifies
  (certified, of fits)."""
  from .stages import SCORED

  out = []
  for stage in SCORED:
    x = ts[ts.stage == stage]
    if not len(x):
      continue
    a = accuracy(x).join(by_maturity(x))
    ok = f[f.ok.astype(bool)]
    col = f"certifies_{stage}"
    for m in a.index:
      g = ok[ok.model == m]
      a.loc[m, "fits"] = len(g)
      if col in g:
        a.loc[m, "certified"] = int(g[col].eq(True).sum())
    out.append(a.assign(stage=stage))
  t = pd.concat(out).rename_axis("model").reset_index()
  order = {m: i for i, m in enumerate(models_in(ts))}
  t["o"] = t.model.map(order)
  t["s"] = t.stage.map({s: i for i, s in enumerate(SCORED)})
  t = t.sort_values(["o", "s"]).drop(columns=["o", "s"])
  return t.set_index(["model", "stage"])


# Stages grouped as tab:time reports them, each the median of the per-fit
# sum: every repair (of the fitted slices and of failing gaps) and every
# exact check (of the fitted slices, with the inserted slices, of the gaps).
GROUPS = {
  "repairs": ("repair", "gap_repair"),
  "checks": ("certify", "certify_inserted", "gap_certify"),
}


def stage_times(fits, by):
  """Median ms of every stage (stages.STAGES), of the GROUPS of stages (the
  median of the per-fit sum), of the rest and of the total per `by` groups
  of timed fits, with the counts of gaps summed."""
  from .stages import COUNTS, STAGES

  cols = [f"{s}_ms" for s in STAGES if f"{s}_ms" in fits]
  if not cols:
    return pd.DataFrame()
  x = fits[fits[cols].notna().all(axis=1)].copy()
  sums = [k for k, v in GROUPS.items() if all(f"{s}_ms" in fits for s in v)]
  for k in sums:
    x[f"{k}_ms"] = x[[f"{s}_ms" for s in GROUPS[k]]].sum(axis=1)
  g = x.groupby(by)
  out = g[[*cols, *(f"{k}_ms" for k in sums), "other_ms", "ms"]].median()
  names = [c.removesuffix("_ms") for c in cols]
  out.columns = [*names, *sums, "other", "total"]
  for c in COUNTS:
    if c in x:
      out[c] = g[c].sum()
  out["fits"] = g.size()
  return out


def run_stage_times(f):
  """stage_times of a data set's runs, from the stage times in the status
  (under the run's parallel load; total: fit_ms less any diagnostic)."""
  from .stages import COUNTS

  st = pd.DataFrame(list(status(f)), index=f.index)
  if "stages" not in st:
    return pd.DataFrame()
  st = st[st.stages.map(lambda d: isinstance(d, dict))]
  x = pd.DataFrame(list(st.stages), index=st.index).add_suffix("_ms")
  diag = st.diagnostic_ms.fillna(0) if "diagnostic_ms" in st else 0.0
  x["ms"] = f.fit_ms[st.index] - diag
  x["other_ms"] = x.ms - st.stages.map(lambda d: sum(d.values()))
  for c in COUNTS:
    if c in st:
      x[c] = st[c]
  x["model"] = f.model[st.index].astype(str)
  return stage_times(x, "model").reindex(models_in(x))


def timing(path):
  """Table tab:time: median single-core ms per data set and model, over
  every timed fit, with the stages of the certified arms (stage_times),
  the CVI arms' own clock (cvi_total: CVI's fit; cvi_compile; cvi_solve:
  Clarabel's; cvi_rows, cvi_build where recorded; passes). total_solver is
  the total with CVI's fit reduced to its solver, as CVI's paper times it:
  the median of total - cvi_total + cvi_solve, taken per fit. Also the
  ratio of each total to smileforge's, per-input ranges, and the cost of
  certifying the published surface alone."""
  tj = json.loads(Path(path).read_text())
  fits = pd.DataFrame(tj["fits"])
  fits["set"] = np.select(
    [fits.input.str.startswith("syn/"), fits.input.str.contains("/btc/")],
    ["synthetic", "btc"],
    "spx",
  )
  sets = ["synthetic", "btc", "spx"]
  med = fits.groupby(["set", "model"]).ms.median().unstack("model")
  med = med.reindex(index=sets, columns=models_in(fits))
  ratio = med[models_in(fits)].div(med[BASE], axis=0).drop(columns=BASE)
  day = fits.groupby(["set", "input", "model"]).ms.median()
  spread = day.groupby(["set", "model"]).agg(["min", "max"])
  g = fits.groupby(["set", "model"])
  idx = pd.MultiIndex.from_tuples(
    [(s, m) for s in sets for m in models_in(fits) if (s, m) in g.groups],
    names=["set", "model"],
  )
  tab = stage_times(fits, ["set", "model"]).reindex(idx)
  for c in ("total", "build", "compile", "solve", "rows"):
    col = "cvi_total_ms" if c == "total" else f"{c}_ms"
    if col in fits and fits[col].notna().any():
      tab[f"cvi_{c}"] = g[col].median()
  if "passes" in fits:
    tab["passes"] = g.passes.median()
  tab["total"] = g.ms.median()
  if "cvi_total_ms" in fits and "solve_ms" in fits:
    ms = fits.ms - fits.cvi_total_ms + fits.solve_ms
    ms = ms.groupby([fits.set, fits.model]).median()
    tab.insert(tab.columns.get_loc("total") + 1, "total_solver", ms)
  cert = pd.DataFrame(tj.get("certify", []))
  if len(cert):
    fit_ms = fits[fits.model == BASE].groupby("input").ms.median()
    cert["fit_ms"] = cert.input.map(fit_ms)
    cert["share"] = cert.certify_ms / cert.fit_ms
    cert["ms_per_slice"] = cert.certify_ms / cert.slices
  return tj["cpu"], tab, ratio, spread, cert, fits


def fmt(df, digits=4):
  def cell(v):
    if isinstance(v, float) and np.isfinite(v):
      return str(int(v)) if v.is_integer() else f"{v:.{digits}g}"
    return v

  return df.map(cell).to_markdown()


def main(results, datasets=None, dest=None):
  results = Path(results)
  dest = Path(dest) if dest else results / "report"
  dest.mkdir(parents=True, exist_ok=True)
  md = ["# Benchmark evidence (`python -m experiments.benchmark report`)\n"]
  md.append(
    f"Paired intervals: {BOOT} resamples, numpy default_rng({SEED}) per "
    "comparison; blocks are ISO weeks (markets on synthetic data).\n"
  )
  times = []  # per-stage times, of the runs and of the single-core step
  for ds in datasets or DATASETS:
    if not run_dirs(results, ds):
      md.append(f"## {ds}: no runs in {results}\n")
      continue
    t, f = load(results, ds)
    info = data_summary(t, f, ds)
    acc, mat, pair = accuracy(t), by_maturity(t), paired(t)
    aud, gap, cert = audit(f), gaps(t, f), certification(f)
    acc.to_csv(dest / f"{ds}_accuracy.csv")
    cert.to_csv(dest / f"{ds}_certification.csv")
    mat.to_csv(dest / f"{ds}_maturity.csv")
    pair.to_csv(dest / f"{ds}_paired.csv", index=False)
    cvi = "CVI" in models_in(t)
    if cvi:
      pair_cvi = paired(t, "CVI")
      pair_cvi.to_csv(dest / f"{ds}_paired_cvi.csv", index=False)
    aud.to_csv(dest / f"{ds}_audit.csv")
    gap.to_csv(dest / f"{ds}_gaps.csv", index=False)
    unit = (
      "truth IV RMSE, bp (pooled)"
      if "se" in t
      else "mean distance outside the spread, half-spreads (per snapshot,"
      " then averaged)"
    )
    md += [
      f"## {ds}\n",
      f"Runs: {', '.join(d.name for d in run_dirs(results, ds))}. "
      f"{info['snapshots']} of {info['expected']} snapshots; "
      f"{info['expiries_min']} to {info['expiries_max']} expiries and "
      f"{info['quotes_min']} to {info['quotes_max']} quotes each.\n",
      f"### Accuracy ({unit}; inside: % of all held-out quotes; "
      "unpriced: count)\n",
      fmt(acc),
      "\n### By maturity class\n",
      fmt(mat),
      f"\n### Paired difference, model minus {BASE}, on the quotes both "
      "price\n",
      fmt(pair.set_index(["model", "stratum", "level"]).reset_index()),
    ]
    if cvi:
      md += [
        "\n### Paired difference, model minus CVI, on the quotes both price\n",
        fmt(pair_cvi),
      ]
    if "se" in t:
      for by, x in synthetic_strata(t).items():
        x.to_csv(dest / f"{ds}_strike_wing_by_{by}.csv")
        md += [f"\n### Strike blocks and wings by {by} (truth RMSE)\n", fmt(x)]
    md += [
      "\n### Failures and external audit of the fits to all quotes\n",
      fmt(aud),
      "\n### Certification, repairs and fit time (ms, median over the "
      "run's fits, under its parallel load)\n",
      fmt(cert),
      "\n### Gaps without inserted slices\n",
      fmt(gap) if len(gap) else "none",
      "\n",
    ]
    ts = stage_load(results, ds)
    if ts is not None:
      sa = stage_accuracy(ts, f)
      sa.to_csv(dest / f"{ds}_stage_accuracy.csv")
      md += [
        "### Accuracy after each stage (fit, repair: fitted slices and "
        "the plain blend; insert: inserted slices as built; final: as "
        "published), and the fits whose surface certifies there\n",
        fmt(sa),
        "\n",
      ]
    rt = run_stage_times(f)
    if len(rt):
      times.append(
        rt.assign(set=ds, source="run").set_index("set", append=True)
      )
      md += [
        "### Time of each stage (ms, median over the run's fits, under "
        "its parallel load)\n",
        fmt(rt),
        "\n",
      ]
    print(f"reported {ds}", flush=True)
  path = results / "timing.json"
  if path.exists():
    cpu, tab, ratio, spread, cert, _ = timing(path)
    tab.to_csv(dest / "timing.csv")
    times.append(tab.assign(source="single core"))
    cert.to_csv(dest / "certificate_cost.csv", index=False)
    md += [
      "## Time (ms, median over every timed fit, one core)\n",
      f"CPU: {cpu.get('cpu')}; Python {cpu.get('python')}, NumPy "
      f"{cpu.get('numpy')}, SciPy {cpu.get('scipy')}. Stages of the "
      "certified arms (stages.STAGES) and the rest of the fit (other), "
      "each a median, so they need not add up to the total; counts of "
      "gaps summed over the fits\n",
      fmt(tab),
      "\n### Ratio to smileforge\n",
      fmt(ratio),
      "\n### Range of per-input medians\n",
      fmt(spread),
      "\n### Certifying the published surface (median ms; share of the "
      "median smileforge fit)\n",
      fmt(cert) if len(cert) else "none",
      "\n",
    ]
  if times:
    st = pd.concat([x.reset_index() for x in times], ignore_index=True)
    st.to_csv(dest / "stage_time.csv", index=False)
  if (results / "cvi-diagnosis").is_dir():
    from .diagnose import table

    diag = table(results)
    diag.to_csv(dest / "cvi_diagnosis.csv")
    md += [
      "## Where the audit flags CVI and LSCW as fitted (`diagnose`)\n",
      "Columns DATASET-MODEL, or DATASET for CVI\n",
      fmt(diag),
      "\n",
    ]
  (dest / "RESULTS.md").write_text("\n".join(md))
  print(f"wrote {dest}")
