"""Aggregate result directories into committed tables and figures.

Reads $SMILEFORGE_DATA/results/<run>/*.{targets,fits}.parquet and writes
$SMILEFORGE_DATA/results/report/*.csv, *.md and figures. Only the plot used by
docs/benchmark.md is also written into the repository (docs/figures).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DATA, REPO

RUNS = {
  "synthetic": ["synthetic-default"],
  "crypto-live": ["crypto-live-default", "crypto-live-refined"],
  "crypto-dev": ["crypto-dev-default"],
  "crypto-dev-tuning": ["crypto-dev-tuning"],
  "crypto-test": ["crypto-test-default"],
  "crypto-test-tuned": ["crypto-test-tuned"],
  "spx": ["spx-default"],
  "spx-dev": ["spx-dev-default"],
  "spx-test": ["spx-test-default", "spx-test-comparators"],
}

DEST = DATA / "results" / "report"
FIGURES = REPO / "docs" / "figures"
ORDER = [
  "smileforge",
  "smileforge-r0",
  "CVI",
  "SVI",
  "SSVI",
]


def load(results, run):
  runs = [run] if isinstance(run, str) else run
  ds = [Path(results) / r for r in runs if (Path(results) / r).exists()]
  t = [
    pd.read_parquet(p) for d in ds for p in sorted(d.glob("*.targets.parquet"))
  ]
  f = [pd.read_parquet(p) for d in ds for p in sorted(d.glob("*.fits.parquet"))]
  if not f:
    return None, None
  return (pd.concat(t, ignore_index=True) if t else pd.DataFrame()), pd.concat(
    f, ignore_index=True
  )


def accuracy(t, by=("model",)):
  t = t.assign(
    iv_err=1e4 * (t.pred_iv - t.mid_iv), avail=np.isfinite(t.pred_iv)
  )
  if "true_iv" in t:
    t = t.assign(truth_err=1e4 * (t.pred_iv - t.true_iv))
  g = t.groupby(list(by))
  out = pd.DataFrame(
    {
      "targets": g.size(),
      "coverage": g.avail.mean(),
      "inside_all": g.inside.mean(),  # failures count as outside
      "inside_priced": g.apply(
        lambda x: x.inside[x.avail].mean(), include_groups=False
      ),
      "dist_median": g.dist.median(),
      "dist_mean": g.dist.mean(),
      "dist_p90": g.dist.quantile(0.9),
      "iv_rmse_bp": g.iv_err.apply(lambda x: np.sqrt(np.nanmean(x**2))),
      "iv_mad_bp": g.iv_err.apply(lambda x: np.nanmedian(np.abs(x))),
    }
  )
  if "truth_err" in t:
    out["truth_rmse_bp"] = g.truth_err.apply(
      lambda x: np.sqrt(np.nanmean(x**2))
    )
  return out


def reliability(f):
  f = f.copy()
  st = f.status.fillna("{}").map(lambda s: json.loads(s) if s else {})
  f["nonconverged"] = st.map(lambda d: d.get("converged") is False)
  f["solver_bad"] = st.map(
    lambda d: (
      (d.get("solver_status") not in (None, "optimal", "optimal_inaccurate"))
      or (isinstance(d.get("status"), int) and d.get("status") <= 0)
      or (isinstance(d.get("status"), list) and min(d.get("status")) <= 0)
    )
  )
  f["unavailable"] = f.n_test - f.n_pred
  f["refine_rejected"] = st.map(lambda d: d.get("refine_rejected", 0))
  for c in ("error_class",):
    if c not in f:
      f[c] = None
  g = f.groupby("model")
  return pd.DataFrame(
    {
      "fits": g.size(),
      "failed": g.ok.apply(lambda x: int((~x.astype(bool)).sum())),
      "violation": g.error_class.apply(lambda x: int((x == "Violation").sum())),
      "inconclusive": g.error_class.apply(
        lambda x: int((x == "Inconclusive").sum())
      ),
      "other_error": g.apply(
        lambda x: int(
          (
            (~x.ok.astype(bool))
            & ~x.error_class.isin(["Violation", "Inconclusive"])
          ).sum()
        ),
        include_groups=False,
      ),
      "nonconverged": g.nonconverged.sum(),
      "solver_flag": g.solver_bad.sum(),
      "refine_gaps_rejected": g.refine_rejected.sum(),
      "unavailable_targets": g.unavailable.sum(),
      "test_targets": g.n_test.sum(),
      "fit_ms_median": g.fit_ms.median(),
      "fit_ms_p95": g.fit_ms.quantile(0.95),
    }
  )


def audit_table(f):
  full = f[(f.split == "full") & f.ok.astype(bool)]
  cols = ["bounds", "slope", "convexity", "calendar"]
  rows = {}
  for m, g in full.groupby("model"):
    r = {
      "fits": len(g),
      "guarantee": g.guarantee.iat[0],
      "time_interp": g.time_interp.iat[0],
    }
    for c in cols:
      n = g.get(f"audit_{c}_n")
      if n is None:
        continue
      r[f"{c}_fits_flagged"] = int((n > 0).sum())
      r[f"{c}_share_points"] = float(n.sum() / g[f"audit_{c}_checks"].sum())
      r[f"{c}_worst"] = float(g[f"audit_{c}_worst"].max())
    r["audit_ms_median"] = (
      float(g.audit_ms.median()) if "audit_ms" in g else np.nan
    )
    rows[m] = r
  return pd.DataFrame(rows).T


def per_snapshot(t, base="smileforge"):
  s = (
    t.groupby(["snapshot", "model"])
    .agg(dist=("dist", "mean"), inside=("inside", "mean"))
    .reset_index()
  )
  p = s.pivot(index="snapshot", columns="model", values="dist")
  return s, p.sub(p[base], axis=0) if base in p else p


BASE = "smileforge"


def paired(h, label, base=BASE):
  """Per-snapshot mean distance on common support, model minus base, with a
  weekly block bootstrap; overall and stratified by split, maturity and
  region."""
  h = h.assign(zone=h.region.str.split("-").str[1])
  rows = []
  for by in (None, "split", "maturity", "zone"):
    groups = [("all", h)] if by is None else list(h.groupby(by))
    for name, g in groups:
      p = g.groupby(["snapshot", "model"]).dist.mean().unstack()
      if base not in p:
        continue
      d = p.sub(p[base], axis=0)
      weeks = (
        pd.to_datetime(d.index.str.extract(r"_(\d{8})T")[0].to_numpy())
        .isocalendar()
        .week.to_numpy()
      )
      for m in d:
        if m != base:
          rows.append(
            dict(
              stratum=by or "all",
              level=name,
              model=m,
              **dict(
                zip(["mean", "lo95", "hi95"], block_ci(d[m].to_numpy(), weeks))
              ),
            )
          )
  ci = pd.DataFrame(rows)
  ci.to_csv(DEST / f"{label}_paired_vs_{base}.csv", index=False)
  show = ci[
    ci.model.isin(
      [
        "smileforge-r0",
        "CVI",
        "SSVI",
      ]
    )
  ]
  show = show.assign(
    ci=show.apply(
      lambda r: f"{r['mean']:+.3f} [{r.lo95:+.3f}, {r.hi95:+.3f}]", axis=1
    )
  )
  return [
    f"### Paired difference in mean distance, model minus {base}\n",
    "Common support, per snapshot; 95% interval from a weekly block bootstrap. "
    "Negative means the model is closer to the spread.\n",
    fmt(show.pivot(index=["stratum", "level"], columns="model", values="ci")),
    "\n",
  ]


def block_ci(diff, blocks, n=2000, seed=0):
  """Mean and 95% CI by resampling whole blocks (e.g. ISO weeks)."""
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


def fmt(df, digits=3):
  return (
    df.to_markdown(floatfmt=f".{digits}g")
    if hasattr(df, "to_markdown")
    else df.to_string()
  )


def main(results):
  DEST.mkdir(parents=True, exist_ok=True)
  md = [
    "# Benchmark results "
    "(generated by `python -m experiments.benchmark report`)\n"
  ]
  timing = Path(results) / "timing.json"
  lat = None
  if timing.exists():
    tj = json.loads(timing.read_text())
    for extra in sorted(
      Path(results).glob("timing-*.json")
    ):  # models the main run lacks
      ej = json.loads(extra.read_text())
      have = {r["model"] for r in tj["fits"]}
      for part in ("fits", "audits", "queries", "certify"):
        tj[part] += [r for r in ej.get(part, []) if r["model"] not in have]
    tf = pd.DataFrame(tj["fits"])
    lat = (
      tf.groupby(["input", "model"])
      .ms.agg(median="median", p95=lambda x: x.quantile(0.95))
      .reset_index()
    )
    lat.to_csv(DEST / "latency.csv", index=False)
    md += [
      "## Latency (ms, one thread, interleaved)\n",
      f"CPU: {tj['cpu']}\n",
      fmt(
        lat.pivot(index="model", columns="input", values="median").reindex(
          ORDER
        )
      ),
      "\n",
    ]
    md += [
      "## Batched queries (ms per 10,000 strikes)\n",
      fmt(
        pd.DataFrame(tj["queries"])
        .groupby(["model", "where"])
        .ms.median()
        .unstack()
      ),
      "\n",
    ]
    md += [
      "## External audit cost (ms)\n",
      fmt(
        pd.DataFrame(tj["audits"]).groupby("model").audit_ms.median().to_frame()
      ),
      "\n",
    ]
    if tj.get("certify"):
      cert = pd.DataFrame(
        tj["certify"]
      )  # base surface; -r4 certifies more slices
      cert = cert[~cert.model.str.endswith("-r4")].merge(
        lat, on=["input", "model"]
      )
      cert["share"] = cert.certify_ms / cert["median"]
      cert.to_csv(DEST / "certificate_cost.csv", index=False)
      md += [
        "## Certificate cost inside the smileforge fit "
        "(median ms, share of median fit)\n",
        fmt(cert.pivot(index="model", columns="input", values="share")),
        "\n",
      ]
    if tj.get("first"):
      md += [
        "## First call in a fresh process (ms)\n",
        fmt(pd.DataFrame(tj["first"]).set_index(["input", "model"])),
        "\n",
      ]
    seq = pd.DataFrame(tj["sequential"])
    md += [
      "## Sequential updates, smileforge (12 successive synthetic markets)\n",
      fmt(
        seq[seq.step > 0]
        .groupby("variant")[["ms", "steps", "repairs", "truth_rmse_bp"]]
        .mean()
      ),
      "\n",
    ]
  summary = {}
  for label, run in RUNS.items():
    t, f = load(results, run)
    if f is None:
      continue
    held = t[t.split != "full"]
    acc = accuracy(held).reindex(
      [m for m in ORDER if m in held.model.unique()]
      + sorted(set(held.model) - set(ORDER))
    )
    acc.to_csv(DEST / f"{label}_accuracy.csv")
    key = ["snapshot", "split", "fold", "e", "k"]
    ok = (
      held.assign(a=np.isfinite(held.pred_iv)).groupby(key).a.transform("all")
    )
    common = accuracy(held[ok.to_numpy()]).reindex(acc.index)
    common.to_csv(DEST / f"{label}_accuracy_common.csv")
    accuracy(held, ("split", "model")).to_csv(
      DEST / f"{label}_accuracy_by_split.csv"
    )
    accuracy(held, ("maturity", "region", "model")).to_csv(
      DEST / f"{label}_accuracy_by_stratum.csv"
    )
    rel = reliability(f)
    rel.to_csv(DEST / f"{label}_reliability.csv")
    aud = audit_table(f)
    aud.to_csv(DEST / f"{label}_audit.csv")
    snap, _ = per_snapshot(held)
    snap.to_csv(DEST / f"{label}_per_snapshot.csv", index=False)
    summary[label] = acc
    md += [
      f"## {label}: {t.snapshot.nunique()} snapshots, "
      f"{len(held)} held-out target predictions\n",
      fmt(acc),
      "\n",
      "### Common support "
      f"({int(ok.sum() / held.model.nunique())} "
      "targets priced by every model)\n",
      fmt(common.drop(columns=["coverage", "inside_priced"])),
      "\n",
      "### By split\n",
      fmt(
        accuracy(held, ("split", "model"))[
          ["inside_all", "dist_mean", "iv_mad_bp"]
          + (["truth_rmse_bp"] if "true_iv" in held else [])
        ].unstack(0)
      ),
      "\n",
      "### Reliability\n",
      fmt(rel),
      "\n",
      "### External audit (full fits)\n",
      fmt(aud),
      "\n",
    ]
    if label in ("crypto-test", "crypto-dev", "spx-test", "spx-dev"):
      md += paired(held[ok.to_numpy()], label)
    if label == "crypto-dev-tuning":
      md += tuning(held)
  (DEST / "RESULTS.md").write_text("\n".join(md))
  if lat is not None:
    plot(summary, lat)
  print(f"wrote {DEST}")


def tuning(held):
  """Choose per family on development dates by mean distance on strike and
  wing splits."""

  h = held[held.split.isin(["strike_block", "wing"])]
  score = h.groupby("model").dist.mean()
  choice = score.groupby(score.index.str.split("-").str[0]).idxmin()
  (Path(__file__).parent / "configs").mkdir(exist_ok=True)
  (Path(__file__).parent / "configs" / "frozen.json").write_text(
    json.dumps(
      {
        "selected_on": "crypto-dev (2025-01..06, every 14th day), "
        "mean distance in half-spreads, "
        "strike-block and wing splits",
        "choice": choice.to_dict(),
        "scores": score.round(4).to_dict(),
      },
      indent=1,
    )
    + "\n"
  )
  return [
    "### Tuning on development dates "
    "(equal budget of four configurations per family)\n",
    fmt(score.to_frame("mean_dist")),
    "\n",
    f"Selected: {choice.to_dict()}\n",
  ]


def plot(summary, lat):
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

  pick = {"synthetic": "syn/", "crypto-test": "ome-cache", "spx": "spx/"}
  titles = {
    "synthetic": "synthetic markets",
    "crypto-test": "crypto test",
    "spx": "SPX 2026 (one day)",
  }
  panels = [k for k in pick if k in summary]
  fig, axes = plt.subplots(
    1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False
  )
  colors = {
    "smileforge": "#1f5fa8",
    "CVI": "#c0392b",
    "SVI": "#7f8c8d",
    "SSVI": "#27ae60",
  }
  for ax, label in zip(axes[0], panels):
    acc = summary[label]
    l = (
      lat[lat.input.str.contains(pick[label], regex=False)]
      .groupby("model")[["median", "p95"]]
      .median()
    )
    metric = "truth_rmse_bp" if "truth_rmse_bp" in acc else "dist_mean"
    for m in acc.index:
      if m not in l.index:
        continue
      c = colors[
        "smileforge" if m.startswith("smileforge") else m.split("-")[0]
      ]
      x, y = l.loc[m, "median"], acc.loc[m, metric]
      ax.errorbar(
        x,
        y,
        xerr=[[0], [l.loc[m, "p95"] - x]],
        fmt="o",
        color=c,
        ms=5,
        capsize=2,
      )
      ax.annotate(
        m.replace("smileforge-", ""),
        (x, y),
        fontsize=7,
        # smileforge's labels below its points, the others' above
        xytext=(4, -9) if m.startswith("smileforge") else (4, 3),
        textcoords="offset points",
      )
    ax.set_xscale("log")
    ax.set_xlabel("fit latency, ms (median, bar to p95)")
    ax.set_ylabel(
      "held-out IV RMSE vs truth, bp"
      if metric == "truth_rmse_bp"
      else "held-out distance outside spread\n(mean, half-spreads)"
    )
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    for axis in (ax.xaxis, ax.yaxis):
      axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
      axis.set_minor_formatter(NullFormatter())
    ax.margins(x=0.15, y=0.12)
    ax.set_title(titles[label])
    ax.grid(alpha=0.3)
  fig.tight_layout()
  fig.savefig(DEST / "error_vs_latency.png", dpi=150)
  FIGURES.mkdir(parents=True, exist_ok=True)
  fig.savefig(FIGURES / "error_vs_latency.png", dpi=150)
  fig.savefig(DEST / "error_vs_latency.pdf")
