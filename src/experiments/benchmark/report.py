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
- the gaps where smileforge (or a CVI arm with its layer) keeps no
  inserted slice.

With results/timing.json (`timing`), also the single-core times (table
tab:time) and the cost of certifying the published surface; with
results/cvi-diagnosis (`diagnose`), where the audit flags CVI and whether
its wings satisfy the wing lemma (paragraph Audit of the note).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import MLABEL

DATASETS = ("synthetic", "btc-test", "spx-test")
BASE = "smileforge"
ORDER = ["smileforge", "smileforge-r0", "CVI", "SSVI"]
ORDER += ["CVI-r64", "CVI+layer"]  # cvi_layer.py
ORDER += ["CVI-bern"]  # cvi_bern.py
ORDER += ["CVI-fast"]  # cvi_fast.py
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
  run (fit_ms, under the run's parallel load, not one core); for the
  models that certify, also whether the slices as fitted certify
  (certified_first: CVI+layer's cvi_check is "", CVI-bern's certified;
  smileforge repairs before any check), the fits whose fitted slices the
  repair moves (repaired: a repair step for smileforge and CVI+layer,
  CVI-bern's fallback repair), the check that rejects the slices as fitted
  (rejected_*), the gaps whose inserted slices needed a repair
  (gaps_repaired), and the medians of the time split recorded in the
  status (f_ms: fit and inserted slices; r_ms: repairs; c_ms: exact
  checks)."""
  rows = {}
  for m, g in f.groupby("model"):
    st = pd.DataFrame(list(status(g)), index=g.index)
    r = dict(
      fits=len(g),
      failed=int((~g.ok.astype(bool)).sum()),
      fit_ms=float(g.fit_ms.median()),
    )
    if "cvi_check" in st:  # CVI+layer
      first = st.cvi_check.dropna()  # absent if CVI's own solve failed
      r["certified_first"] = int(first.eq("").sum())
      r["repaired"] = int(st.repairs.fillna(0).gt(0).sum())
      st = st.assign(
        f_ms=st.cvi_ms + st.slices_ms, r_ms=st.repair_ms, c_ms=st.certify_ms
      )
    elif "certified" in st:  # CVI-bern
      first = st.check.dropna() if "check" in st else pd.Series([], dtype=str)
      r["certified_first"] = int(st.certified.eq(True).sum())
      r["repaired"] = int(st.certified.eq(False).sum())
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


def timing(path):
  """Table tab:time: median single-core ms per data set and model, over
  every timed fit; smileforge's split into f (fit of the expiries and
  building the inserted slices), r (every repair) and c (every exact
  certificate), each a median of its own (remainder_ms: the median total
  minus the medians of the parts); per-input ranges; the cost of
  certifying the published surface alone."""
  tj = json.loads(Path(path).read_text())
  fits = pd.DataFrame(tj["fits"])
  fits["set"] = np.select(
    [fits.input.str.startswith("syn/"), fits.input.str.contains("/btc/")],
    ["synthetic", "btc"],
    "spx",
  )
  med = fits.groupby(["set", "model"]).ms.median().unstack("model")
  med = med.reindex(index=["synthetic", "btc", "spx"], columns=models_in(fits))
  ratio = med[models_in(fits)].div(med[BASE], axis=0).drop(columns=BASE)
  day = fits.groupby(["set", "input", "model"]).ms.median()
  spread = day.groupby(["set", "model"]).agg(["min", "max"])
  # Every model whose fits are split (smileforge, CVI+layer).
  split_models = (
    fits[fits.repair_ms.notna()].model.unique() if "repair_ms" in fits else ()
  )
  for m in models_in(fits[fits.model.isin(split_models)]):
    sf = fits[fits.model == m]
    parts = ["fit_ms", "slices_ms", "repair_ms", "certify_ms"]
    sf = sf.assign(f_ms=sf.fit_ms + sf.slices_ms)
    g = sf.groupby("set")
    split = g[["f_ms", *parts, "repair_calls", "certify_calls"]].median()
    for c in ("f_ms", "repair_ms", "certify_ms"):
      share = (sf[c] / sf.ms).groupby(sf.set).median()
      split[c.replace("_ms", "_share")] = share
    # The parts add up fit by fit; their medians need not add up.
    split["remainder_ms"] = g.ms.median() - split[parts].sum(axis=1)
    med = med.join(split.add_prefix(f"{m}_"), how="left")
  cert = pd.DataFrame(tj.get("certify", []))
  if len(cert):
    fit_ms = fits[fits.model == BASE].groupby("input").ms.median()
    cert["fit_ms"] = cert.input.map(fit_ms)
    cert["share"] = cert.certify_ms / cert.fit_ms
    cert["ms_per_slice"] = cert.certify_ms / cert.slices
  return tj["cpu"], med, ratio, spread, cert, fits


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
    print(f"reported {ds}", flush=True)
  path = results / "timing.json"
  if path.exists():
    cpu, med, ratio, spread, cert, _ = timing(path)
    med.to_csv(dest / "timing.csv")
    cert.to_csv(dest / "certificate_cost.csv", index=False)
    md += [
      "## Time (ms, median over every timed fit, one core)\n",
      f"CPU: {cpu.get('cpu')}; Python {cpu.get('python')}, NumPy "
      f"{cpu.get('numpy')}, SciPy {cpu.get('scipy')}\n",
      fmt(med),
      "\n### Ratio to smileforge\n",
      fmt(ratio),
      "\n### Range of per-input medians\n",
      fmt(spread),
      "\n### Certifying the published surface (median ms; share of the "
      "median smileforge fit)\n",
      fmt(cert) if len(cert) else "none",
      "\n",
    ]
  if (results / "cvi-diagnosis").is_dir():
    from .diagnose import table

    diag = table(results)
    diag.to_csv(dest / "cvi_diagnosis.csv")
    md += [
      "## Where the audit flags CVI, and its wings (`diagnose`)\n",
      fmt(diag.T),
      "\n",
    ]
  (dest / "RESULTS.md").write_text("\n".join(md))
  print(f"wrote {dest}")
