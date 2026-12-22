"""Regression benchmark on the replay fixtures: python -m experiments.replay.

Non-timing outputs must match data/fixtures/replay_measured.json."""

import json
import platform
from time import perf_counter_ns

import numpy as np
import scipy

from smileforge import G5, G8, Rejected, Surface, certify, fit, project
from smileforge.exact import clear_cache

from . import REPO, legacy_projection
from .demo import synthetic

DATA = REPO / "data" / "fixtures"
G7 = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
G10 = (-5.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5)
GRIDS = {"5": G5, "7": G7, "8": G8, "10": G10}


def bars():
  q = np.loadtxt(DATA / "replay_bars.csv", delimiter=",")
  return q[np.lexsort((q[:, 1], q[:, 0]))]


def to_iv(data):
  # Only total variances are identified. Use ranks for T, with corresponding
  # synthetic IVs and errors, so the objective is exactly in total-variance
  # units.
  rank, k, w, error = data.T
  return np.c_[rank, k, np.sqrt(w / rank), error / (2 * np.sqrt(rank * w))]


def scores(grid, term_sd):
  b = bars()
  folds = np.concatenate(
    [(np.arange(sum(b[:, 0] == j)) // 2) % 5 for j in np.unique(b[:, 0])]
  )
  out = np.zeros(len(b))
  train = np.zeros_like(out)
  for f in range(-1, 5):
    surface = fit(to_iv(b[folds != f]), grid, term_sd=term_sd).surface
    test = (folds == f) if f >= 0 else (folds >= 0)
    target = out if f >= 0 else train
    for t in np.unique(b[:, 0]):
      where = test & (b[:, 0] == t)
      _, k, w, e = b[where].T
      target[where] = (t * surface.iv(t, k) ** 2 - w) / e
  return {
    "fit_fraction": float(np.mean(abs(train) <= 1)),
    "held_n": int(np.sum(abs(out) <= 1)),
    "held_total": len(out),
    "held_mae": float(np.mean(abs(out))),
    "held_max": float(np.max(abs(out))),
  }


def experiment(case, runs=20, term_sd=0.15):
  square, within, iterations = [], [], []
  rejected = 0
  for seed in range(17, 17 + runs):
    truth, quotes, held = synthetic(case, seed=seed)
    try:
      res = fit(quotes, term_sd=term_sd)
    except Rejected:
      rejected += 1
      continue
    errors = np.concatenate(
      [res.surface.iv(t, k) - truth.iv(t, k) for t, k in held]
    )
    square.append(np.mean(errors**2))
    within.append(res.within_error)
    iterations.append(res.repairs)
  return {
    "inputs": len(quotes),
    "trials": runs,
    "rejected": rejected,
    "truth_rmse_bp": float(1e4 * np.sqrt(np.mean(square))) if square else None,
    "mean_repairs": float(np.mean(iterations)) if iterations else None,
    "mean_coverage": float(np.mean(within)) if within else None,
  }


def elapsed(fn, reps=81):
  fn()  # warm libraries and grid basis coefficients only
  ms = []
  for _ in range(reps):
    clear_cache()  # time every certificate from scratch
    start = perf_counter_ns()
    fn()
    ms.append((perf_counter_ns() - start) / 1e6)
  return {
    "median": float(np.median(ms)),
    "p95": float(np.percentile(ms, 95)),
    "n": reps,
  }


def comparison(out, base):
  d = out - base
  d[:, 0] = np.log(out[:, 0] / base[:, 0])
  return float(0.5 * np.sum((d / ([0.01] + [0.1] * 7)) ** 2))


def timing():
  q = to_iv(bars())
  s = fit(q, term_sd=0.15).fitted
  p = np.loadtxt(DATA / "replay_parameters_a.csv", delimiter=",")
  dates = np.arange(1, len(p) + 1)

  def fast():
    return project(dates, p)[0]

  def slow():
    return Surface(dates, legacy_projection.project(p))

  a, b = fast(), slow()
  out = {
    "projection_fast": elapsed(fast),
    "projection_slsqp": elapsed(slow, 11),
    "fast_cost": comparison(np.array(a.parameters), p),
    "slsqp_cost": comparison(np.array(b.parameters), p),
    "replay_fit": elapsed(lambda: fit(q, term_sd=0.15)),  # refined
    "replay_fit_unrefined": elapsed(lambda: fit(q, term_sd=0.15, slices=0)),
    "replay_certify": elapsed(lambda: certify(G8, s.parameters)),
  }
  for case, n in (
    ("smooth", 12),
    ("sparse", 12),
    ("event", 12),
    ("smooth", 24),
  ):
    _, quotes, _ = synthetic(case, n=n)
    out[case + str(n)] = elapsed(lambda q=quotes: fit(q, term_sd=0.15))
  return out


def main():
  info = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "grid_tests": {},
    "synthetic": {},
  }
  for name, grid in GRIDS.items():
    info["grid_tests"][name] = {
      "separate": scores(grid, None),
      "pooled": scores(grid, 0.15),
    }
  for case in ("smooth", "sparse", "event", "outliers"):
    info["synthetic"][case] = experiment(case)
  info["synthetic"]["sparse_unpooled"] = experiment("sparse", term_sd=None)
  info["time_ms"] = timing()
  print(json.dumps(info, indent=2))


if __name__ == "__main__":
  main()
