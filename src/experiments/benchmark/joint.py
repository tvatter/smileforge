"""Experiment (branch exp/joint-repair): the certificate as a final gate.

The default pipeline fits the expiries, repairs the fitted slices,
certifies them, inserts slices in each gap and certifies the refined
surface; when that fails, each gap is certified on its own, a failing gap's
inserted slices are repaired with the fitted slices held fixed, two
candidates are certified (repaired, repaired with linear tails), and a gap
where both fail keeps the plain blend. The certificate thus also triggers
repairs and selects candidates.

The candidates certify once, at the end, and repair wherever the float rows
of `repair` are violated, whether or not the certificate would pass
(`certify_once`):

- J1: fit, repair the fitted slices (as now), insert, repair the inserted
  slices of each gap with the fitted slices held fixed (the refine metric),
  certify once;
- J2: fit, repair the fitted slices (as now), insert, one joint repair of
  fitted and inserted slices where the float rows are violated: each run
  of such gaps with one more gap on each side, the fitted slices inside
  free in the fit's metric, the inserted ones in the refine metric; then
  certify once.

Neither selects candidates with the certificate, so neither re-linearizes
the tails after its repair. On a final rejection (the rare path), each gap
is certified on its own and a failing gap keeps the blend; if the fitted
slices alone then fail, the fit is rejected (no surface).

The joint repair as first posed, fit, insert, one repair of all slices,
is impractical with repair's dense dual solve; see `certify_once`.

Selection rule, fixed before any run: see `RULE`.

    python -m experiments.benchmark run spx-dev --models joint --name NAME
    python -m experiments.benchmark.joint SPX_DIR BTC_DIR SYN_DIR
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .models import Fitted, Smileforge, _train

RULE = """\
Development data only: spx-dev (121 days), crypto-dev restricted to BTC
(13 snapshots), synthetic (60 markets). No test set is run or scored.
Paired per-snapshot differences, candidate minus default (smileforge), on
common support (targets both price): mean distance outside the spread on
SPX and BTC, 95% weekly-block bootstrap (2,000 resamples, seed 0); truth
IV RMSE per market on synthetic, bootstrap over markets. A candidate is
eligible only if
- on SPX and on BTC, no interval for all designs pooled, strike blocks,
  wings or expiries lies entirely above 0;
- on synthetic, no interval for all designs pooled or any design lies
  entirely above 0;
- every fit of every design and set returns a certified surface;
- on each set, its share of fallback gaps (gaps left on the plain blend,
  spacing included, over all gaps of the full-design fits) is no higher
  than the default's;
- its median full-design pipeline time on spx-dev is no higher than the
  default's (measured in the adapter from the training quotes to the
  certified surface, same worker, models interleaved, per-grid caches
  built before the timer for every model).
Among eligible candidates, prefer J2 (the simplest pipeline), then the
larger median time gain on spx-dev. With none eligible, keep the default.
"""


class _Clock:
  def __init__(self):
    self.ms = dict(certify=0.0, repair=0.0)
    self.calls = dict(certify=0, repair=0)


@contextlib.contextmanager
def _clocked():
  """Time and count the certificate and the repair wherever they run."""
  # By module: the package exports functions named like fit and refine.
  fm, rm, pm, sm = (
    importlib.import_module(f"smileforge.{m}")
    for m in ("fit", "refine", "repair", "surface")
  )
  clock = _Clock()

  def wrap(fn, key):
    def inner(*args, **kw):
      t0 = time.perf_counter()
      try:
        return fn(*args, **kw)
      finally:
        clock.ms[key] += (time.perf_counter() - t0) * 1e3
        clock.calls[key] += 1

    return inner

  saved = [
    (sm, "certify", sm.certify, "certify"),
    (fm, "repair", fm.repair, "repair"),
    (rm, "repair", rm.repair, "repair"),
    (pm, "repair", pm.repair, "repair"),
  ]
  for mod, name, fn, key in saved:
    setattr(mod, name, wrap(fn, key))
  try:
    yield clock
  finally:
    for mod, name, fn, _ in saved:
      setattr(mod, name, fn)


def _timing(clock, total):
  return dict(
    t_total=total,
    t_certify=clock.ms["certify"],
    t_repair=clock.ms["repair"],
    t_other=total - clock.ms["certify"] - clock.ms["repair"],
    certify_calls=clock.calls["certify"],
    repair_calls=clock.calls["repair"],
  )


def _warm(model, prep):
  """Build the per-grid caches (basis, repair's system, the exact basis
  coefficients) before the timer starts, so that whichever model runs
  first on a grid does not pay for the others: every model is timed warm.
  """
  from smileforge import coverage_grid
  from smileforge.exact import basis_coefficients
  from smileforge.repair import _system
  from smileforge.surface import basis

  tr = _train(prep, 1)
  grid = model.grid or coverage_grid(np.c_[tr["T"], tr.k, tr.mid_iv])
  basis(grid), _system(grid), basis_coefficients(grid)


class Default(Smileforge):
  """The default, timed in the same way as the candidates."""

  def fit(self, prep, start=None, prior_center=None, previous=None):
    _warm(self, prep)
    with _clocked() as clock:
      t0 = time.perf_counter()
      out = Smileforge.fit(self, prep, start, prior_center, previous)
      total = (time.perf_counter() - t0) * 1e3
    out.status.update(_timing(clock, total), gaps=len(out.pillars) - 1)
    return out


_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError)


def _decode(y):
  out = y.copy()
  out[:, 0] = np.exp(y[:, 0])
  return out


def _project(grid, x, metric, **kw):
  """repair under fit's floating-point checks; Rejected if it cannot."""
  from smileforge import Rejected

  pm = importlib.import_module("smileforge.repair")
  try:
    with np.errstate(over="raise", invalid="raise", divide="raise"):
      return pm.repair(grid, x, metric, **kw)
  except _ERRORS as exc:
    raise Rejected("Could not solve the local projection") from exc


def _dense(h, n, d):
  """The dense lower factor L of fit's metric L L^T from its banded form."""
  L = np.zeros((n * d, n * d))
  for k in range(len(h)):
    L[np.arange(k, n * d), np.arange(n * d - k)] = h[k, : n * d - k]
  return L


def _window_metric(L, fitted, free, block):
  """Rows A of a window of the stack to A times the inverse metric: the
  fit's metric restricted to the window's free fitted slices (the
  principal block of L L^T, the other slices held fixed), the refine
  block on its inserted slices, zero on its fixed slices. fitted holds the
  fit's index of each fitted slice of the window, -1 for inserted ones."""
  from scipy.linalg import cho_factor, cho_solve

  d = len(block)
  F = np.flatnonzero((fitted >= 0) & free)
  I = np.flatnonzero(fitted < 0)
  cf = (F[:, None] * d + np.arange(d)).ravel()
  ci = (I[:, None] * d + np.arange(d)).ravel()
  rows = L[(fitted[F][:, None] * d + np.arange(d)).ravel()]
  factor = cho_factor(rows @ rows.T) if len(F) else None
  inv = np.linalg.inv(block)

  def solve(A):
    m = len(A)
    HA = np.zeros_like(A)
    if factor is not None:
      HA[:, cf] = cho_solve(factor, A[:, cf].T).T
    if len(I):
      HA[:, ci] = (A[:, ci].reshape(m, len(I), d) @ inv).reshape(m, -1)
    return HA

  return solve


def _windows(flagged, gaps):
  """Runs of flagged gaps, each extended by one gap on each side (within
  0..gaps-1), overlapping ones merged: (first gap, last gap, extended on
  the left, extended on the right)."""
  out = []
  for i in sorted(flagged):
    lo, hi = max(i - 1, 0), min(i + 1, gaps - 1)
    if out and lo <= out[-1][1]:
      out[-1][1] = hi
    else:
      out.append([lo, hi])
  return [(lo, hi, lo not in flagged, hi not in flagged) for lo, hi in out]


def certify_once(times, grid, x, h, slices, mode):
  """The candidate pipelines from fit's estimate x (log a, shape) and its
  metric h. Returns the certified surface, its fitted rows and counters.

  J1 repairs the fitted slices (fit's repair), then each gap's inserted
  slices with the fitted ones held fixed, as refine does, wherever the
  float rows of repair are violated. J2 repairs the fitted slices (fit's
  repair), then fitted and inserted slices together where the float rows
  are violated, the fitted ones free in the fit's metric (_windows).

  A joint repair of all slices from the unrepaired fitted ones, or of the
  whole stack at once, is impractical: interpolating unrepaired slices
  multiplies the violated rows by about five, the whole stack has about
  five times the variables, and the dense dual solve of repair grows with
  the cube of the rows."""
  from smileforge import Rejected, Surface
  from smileforge.refine import _insertion

  t = np.asarray(times, float)
  n, d = x.shape
  info: dict = dict(joint_steps=0, fitted_steps=0, rare_path=False)
  y, info["fitted_steps"] = _project(grid, x, h)
  P = _decode(y)
  if n < 2 or not slices:
    info.update(repaired=0, fallback=0, checks="")
    return Surface(t, P, grid), P, info
  block, inserted, _ = _insertion(t, P, grid, slices)
  checks, steps, repaired = {}, [], set()
  T, R, owner = [t[:1]], [P[:1]], [[-1]]
  for i in range(n - 1):
    ti, q = inserted(i)
    if not (np.diff(np.r_[t[i], ti, t[i + 1]]) > 0).all():
      checks[i] = "spacing"
      ti, q = ti[:0], q[:0]
    if mode == "J1" and len(q):
      X = np.r_[P[i : i + 1], q, P[i + 1 : i + 2]]
      X[:, 0] = np.log(X[:, 0])
      fixed = np.r_[True, np.zeros(len(q), bool), True]
      try:
        Y, k = _project(
          grid, X, np.broadcast_to(block, (len(X), d, d)), fixed=fixed
        )
      except Rejected:
        Y, k = X, -1  # as refine: keep the interpolated slices
      steps.append(k)
      # Rows the repair left alone keep their exact values.
      changed = ~(Y == X).all(axis=1)
      q = q.copy()
      q[changed[1:-1]] = _decode(Y[1:-1][changed[1:-1]])
      if changed.any():
        repaired.add(i)
    T += [ti, t[i + 1 : i + 2]]
    R += [q, P[i + 1 : i + 2]]
    owner += [[i] * len(q), [-1]]
  T, R = np.concatenate(T), np.concatenate(R)
  owner = np.concatenate(owner)
  fitted = owner < 0
  windows, before = [], R.copy()
  if mode.startswith("J2"):
    # One joint repair, restricted to the slices that may need to move:
    # each run of gaps with a violated float row, extended by one gap on
    # each side, its outer fitted slices held fixed where extended. J2 and
    # J2r flag a row within repair's margin (gap < pad, as repair stops),
    # J2b only a violated one (gap < 0).
    from smileforge.repair import _cuts

    X = R.copy()
    X[:, 0] = np.log(X[:, 0])
    pad = 2e-7  # as repair's
    cuts = _cuts(grid, X, pad)
    flagged = set()
    at = np.flatnonzero(fitted)
    if cuts is not None:
      A, rhs = cuts
      # Rows are 4 pad - gap.
      flag = 4 * pad if mode == "J2b" else 3 * pad
      touched = np.unique(np.nonzero(A[rhs > flag])[1] // d)
      for j in touched:
        # An inserted slice flags its gap; a fitted slice (a row on two
        # fitted slices: a gap without inserted slices) both its gaps.
        if owner[j] >= 0:
          flagged.add(int(owner[j]))
        else:
          f = int(np.searchsorted(at, j))
          flagged.update(g for g in (f - 1, f) if 0 <= g < n - 1)
    L = _dense(h, n, d) if flagged else None
    for lo, hi, left, right in _windows(flagged, n - 1):
      a, b = at[lo], at[hi + 1]
      windows.append((a, b))
      index = np.where(fitted[a : b + 1], np.cumsum(fitted)[a : b + 1] - 1, -1)
      fixed = np.zeros(b - a + 1, bool)
      fixed[0], fixed[-1] = left, right
      try:
        Y, k = _project(
          grid,
          X[a : b + 1],
          _window_metric(L, index, ~fixed, block),
          fixed=fixed,
        )
      except Rejected:
        # As refine: keep the slices, the certificate decides.
        Y, k = X[a : b + 1], -1
      steps.append(k)
      changed = ~(X[a : b + 1] == Y).all(axis=1)
      R[a : b + 1][changed] = _decode(Y[changed])
      repaired.update(owner[a : b + 1][changed & (owner[a : b + 1] >= 0)])
  info["joint_steps"] = max(steps, default=0)
  info["repaired"] = len(repaired)
  try:
    surface = Surface(T, R, grid)
  except Rejected:
    # The rare path: certify gap by gap, a failing gap keeps the blend.
    # J2r and J2b first certify each window of the joint repair and undo
    # the repair of a window that fails, so that the fitted slices there
    # are fit's again, whose pairs the default certifies.
    info["rare_path"] = True
    if mode in ("J2r", "J2b"):
      for a, b in windows:
        try:
          Surface(T[a : b + 1], R[a : b + 1], grid)
        except Rejected:
          R[a : b + 1] = before[a : b + 1]
          info["undone"] = info.get("undone", 0) + 1
    keep = np.ones(len(T), bool)
    at = np.flatnonzero(fitted)
    for i in range(n - 1):
      if i in checks:
        continue
      lo, hi = at[i], at[i + 1]
      try:
        Surface(T[lo : hi + 1], R[lo : hi + 1], grid)
      except Rejected as e:
        checks[i] = e.check
        keep[lo + 1 : hi] = False
    surface = Surface(T[keep], R[keep], grid)
  info.update(
    fallback=len(checks), checks=",".join(checks[i] for i in sorted(checks))
  )
  return surface, R[fitted], info


def _fit_args(fit_kw, grid, start, prior_center, previous, slices):
  from smileforge import fit

  kw = {
    p.name: p.default
    for p in inspect.signature(fit).parameters.values()
    if p.default is not inspect.Parameter.empty
  }
  kw.update(fit_kw)
  kw.update(
    grid=grid,
    start=start,
    prior_center=prior_center,
    previous=previous,
    slices=slices,
  )
  return [
    kw[k]
    for k in (
      "grid",
      "previous",
      "prior_sd",
      "max_steps",
      "huber",
      "term_sd",
      "start",
      "prior_center",
      "slices",
      "roughness_sd",
    )
  ]


def _iv_at_quotes(grid, P, idx, t, k):
  from smileforge.surface import basis

  a = P[idx, 0]
  f = 1 + np.einsum("ij,ij->i", basis(grid).at(k / a)[0], P[idx, 1:])
  return a * np.sqrt(f / t)


class Joint(Smileforge):
  """A candidate pipeline (mode J1 or J2) on fit's estimate."""

  def __init__(self, name, mode, **fit_kw):
    super().__init__(name, **fit_kw)
    self.mode = mode

  def fit(self, prep, start=None, prior_center=None, previous=None):
    from smileforge.fit import _estimate

    _warm(self, prep)
    with _clocked() as clock:
      t0 = time.perf_counter()
      tr = _train(prep, 1)
      rows = np.c_[tr["T"], tr.k, tr.mid_iv, tr.err]
      args = _fit_args(
        self.fit_kw, self.grid, start, prior_center, previous, self.refine
      )
      times, grid, x, h, steps, slices, idx, t, k, _, _ = _estimate(rows, *args)
      q, P, info = certify_once(times, grid, x, h, slices, self.mode)
      total = (time.perf_counter() - t0) * 1e3
    p = np.array(times)
    status = dict(
      steps=steps,
      repairs=info["fitted_steps"] or info["joint_steps"],
      knots=len(grid),
      refine_rejected=info["fallback"],
      refine_checks=info["checks"],
      refine_repaired=info["repaired"],
      joint_steps=info["joint_steps"],
      rare_path=info["rare_path"],
      undone=info.get("undone", 0),
      gaps=len(p) - 1,
      **_timing(clock, total),
    )
    if prep.train.all():
      # Full design: how far the fitted slices are from the default's
      # (fit's repair alone) at the quoted strikes, outside the timers.
      y, _ = _project(grid, x, h)
      ref = _iv_at_quotes(grid, _decode(y), idx, t, k)
      raw = _iv_at_quotes(grid, _decode(x), idx, t, k)
      move = 1e4 * (_iv_at_quotes(grid, P, idx, t, k) - ref)
      status.update(
        move_bp_max=float(np.abs(move).max()),
        move_bp_rms=float(np.sqrt(np.mean(move**2))),
        move_raw_bp_max=float(1e4 * np.abs(ref - raw).max()),
      )
    return Fitted(
      self.name,
      True,
      p,
      lambda j, k: q.iv(p[j], k),
      lambda T, k: (
        q.iv(T, k) if p[0] < T < p[-1] else np.full(np.shape(k), np.nan)
      ),
      status,
    )


def joint_models():
  """The default, timed as the candidates, and candidates J1 and J2."""
  return [
    Default("smileforge"),
    Joint("smileforge-J1", "J1"),
    Joint("smileforge-J2", "J2"),
  ]


def joint2_models():
  """Second round: the default, J2 as in the first, J2r (J2 with a rare
  path that undoes a failing window's repair) and J2b (J2r flagging only
  violated rows, not rows within the margin)."""
  return [
    Default("smileforge"),
    Joint("smileforge-J2", "J2"),
    Joint("smileforge-J2r", "J2r"),
    Joint("smileforge-J2b", "J2b"),
  ]


# Analysis.

BASE = "smileforge"
LEVELS = ("all", "strike_block", "wing", "expiry")


def _load(d):
  d = Path(d)
  t = pd.concat(
    [pd.read_parquet(p) for p in sorted(d.glob("*.targets.parquet"))],
    ignore_index=True,
  )
  f = pd.concat(
    [pd.read_parquet(p) for p in sorted(d.glob("*.fits.parquet"))],
    ignore_index=True,
  )
  return t, f


def _blocks(snapshots, by_week):
  if not by_week:
    return np.asarray(snapshots)
  day = pd.to_datetime(
    pd.Series(snapshots).str.extract(r"_(\d{8})T")[0], format="%Y%m%d"
  )
  iso = day.dt.isocalendar()
  return (iso.year * 100 + iso.week).to_numpy()


def paired(t, model, value, by_week):
  """Mean per-snapshot difference, model minus BASE, with its 95% block
  bootstrap interval, for each level; value is 'dist' or 'truth'."""
  from .report import block_ci

  t = t[t.model.isin([BASE, model])].copy()
  t["row"] = t.groupby(["snapshot", "split", "fold", "model"]).cumcount()
  key = ["snapshot", "split", "fold", "row"]
  t = t.set_index([*key, "model"])
  pred = t.pred_iv.unstack("model")
  if value == "dist":
    w = t.dist.unstack("model")
  else:
    truth = t.true_iv.xs(BASE, level="model")
    w = pred.sub(truth.reindex(pred.index), axis=0) * 1e4
  common = (np.isfinite(pred[BASE]) & np.isfinite(pred[model])).to_numpy()
  w = w[common].reset_index()
  out = {}
  for level in LEVELS:
    g = w if level == "all" else w[w.split == level]
    if not len(g):
      continue
    if value == "dist":
      s = g.groupby("snapshot")[[BASE, model]].mean()
      d = s[model] - s[BASE]
    else:
      s = g.groupby("snapshot")[[BASE, model]].apply(
        lambda x: np.sqrt((x**2).mean())
      )
      d = s[model] - s[BASE]
    out[level] = (
      *block_ci(d.to_numpy(), _blocks(d.index, by_week)),
      float(s[BASE].mean()),
    )
  return out


def _status(f):
  st = f.status.fillna("{}").map(json.loads)
  return pd.concat([f.reset_index(drop=True), pd.json_normalize(st)], axis=1)


def summary(f):
  """Per model: reliability over all designs; gaps, repairs, fallbacks,
  certificate and timings over the full-design fits."""
  f = _status(f)
  rows = {}
  for m, g in f.groupby("model"):
    full = g[g.split == "full"]
    rows[m] = dict(
      fits=len(g),
      failed=int((~g.ok.astype(bool)).sum()),
      full_fits=len(full),
      gaps=int(full.gaps.sum()),
      fallback=int(full.refine_rejected.sum()),
      fallback_share=float(full.refine_rejected.sum() / full.gaps.sum()),
      fallback_spacing=int(
        full.refine_checks.fillna("").str.count("spacing").sum()
      ),
      fits_with_fallback=float((full.refine_rejected > 0).mean()),
      repaired_gaps_per_fit=float(full.refine_repaired.mean()),
      fits_with_repair=float((full.refine_repaired > 0).mean()),
      rare_path=int(
        full.get("rare_path", pd.Series(False)).fillna(False).sum()
      ),
      certify_calls=float(full.certify_calls.mean()),
      repair_calls=float(full.repair_calls.mean()),
      t_total=float(full.t_total.median()),
      t_other=float(full.t_other.median()),
      t_repair=float(full.t_repair.median()),
      t_certify=float(full.t_certify.median()),
      t_total_mean=float(full.t_total.mean()),
      t_certify_mean=float(full.t_certify.mean()),
      t_repair_mean=float(full.t_repair.mean()),
      move_bp_max=float(full.get("move_bp_max", pd.Series(np.nan)).max()),
      move_bp_max_median=float(
        full.get("move_bp_max", pd.Series(np.nan)).median()
      ),
      move_bp_rms_mean=float(full.get("move_bp_rms", pd.Series(np.nan)).mean()),
    )
  return pd.DataFrame(rows).T


def ratio(f, model):
  """Median over full-design fits of the time ratio model / BASE."""
  f = _status(f)
  full = f[f.split == "full"].pivot_table(
    index="snapshot", columns="model", values="t_total"
  )
  return float((full[model] / full[BASE]).median())


def analyze(spx, btc, syn):
  sets = {}
  for name, d, value, week in (
    ("spx", spx, "dist", True),
    ("btc", btc, "dist", True),
    ("syn", syn, "truth", False),
  ):
    t, f = _load(d)
    if name == "btc":
      t = t[t.snapshot.str.contains("BTC_")]
      f = f[f.snapshot.str.contains("BTC_")]
    sets[name] = (t, f, value, week)
  models = sorted(set(sets["spx"][1].model) - {BASE})
  print(RULE)
  verdict = {}
  for m in models:
    ok = True
    print(f"\n## {m} minus {BASE}\n")
    for name, (t, _, value, week) in sets.items():
      res = paired(t, m, value, week)
      unit = "mean distance" if value == "dist" else "truth RMSE (bp)"
      for level, (mean, lo, hi, base) in res.items():
        bad = lo > 0
        ok &= not bad
        print(
          f"{name:4s} {level:12s} {unit:16s} base {base:8.4f}  "
          f"diff {mean:+.5f} [{lo:+.5f}, {hi:+.5f}]"
          + ("  ABOVE 0" if bad else "")
        )
    for name, (_, f, _, _) in sets.items():
      s = summary(f)
      failed = int(s.loc[m, "failed"])
      share, share0 = s.loc[m, "fallback_share"], s.loc[BASE, "fallback_share"]
      ok &= failed == 0 and share <= share0
      print(
        f"{name:4s} failed fits {failed}, fallback share {share:.4%} "
        f"(default {share0:.4%})"
      )
    s = summary(sets["spx"][1])
    gain = s.loc[BASE, "t_total"] - s.loc[m, "t_total"]
    ok &= gain >= 0
    print(
      f"spx median full pipeline {s.loc[m, 't_total']:.1f} ms "
      f"(default {s.loc[BASE, 't_total']:.1f}); median ratio "
      f"{ratio(sets['spx'][1], m):.3f}"
    )
    verdict[m] = (ok, gain)
    print(f"eligible: {ok}")
  for name, (_, f, _, _) in sets.items():
    print(f"\n## {name}: reliability, repairs, certificate, timings (ms)\n")
    print(summary(f).T.to_string(float_format=lambda v: f"{v:.4g}"))
  eligible = [m for m in models if verdict[m][0]]
  pick = sorted(eligible, key=lambda m: (not m.endswith("J2"), -verdict[m][1]))
  print(f"\nverdict: {pick[0] if pick else 'keep the default'}")


if __name__ == "__main__":
  analyze(*sys.argv[1:4])
