"""The four fits of the note, each a function from the training quotes to the
library's result. A fit makes its slices in its own way; then all four take
the same steps (smileforge.build_surface): certify, repair what the
certificate rejects, and average along rays between the expiries.

The rule that chooses the settings below, on development data, is
report.settings; its candidates are those of `tuning`.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from smileforge import (
  Clamped,
  Rejected,
  build_surface,
  coverage_grid,
  fit_cvi,
  fit_lscw,
)
from smileforge.build import _central

# Chosen on development data, by report.settings.
PENALTY = 1  # P-splines: the weight of the squares of f'' at the knots
SMOOTHING = 0.005  # CVI-optimized: the weight of the total variation of f''
TERM_SD = 1  # CVI-optimized: the scale of the coupling, as in fit_lscw


def _train(prep):
  """The training quotes, the same for every fit: those of the expiries where
  at least one has a volatility at its bid and at its ask. A lone quote whose
  bid is below what the option is worth without volatility says nothing."""
  t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
  two = np.isfinite(t.iv_ask - t.iv_bid)
  return t[two.groupby(t.e).transform("any").to_numpy()]


def p_splines(t, trace, penalty=PENALTY):
  """P-splines (Eilers and Marx, 1996) of total variance on LSCW's knots, each
  expiry on its own: least squares in units of the quotes' errors, with a
  penalty on the squares of f'' at the knots, which are the differences of
  the B-spline coefficients that Li and Cao (2022, arXiv:2201.06808) take on
  uneven knots, where plain ones would charge a straight line. Expiries with
  fewer than five quotes are left to the interpolation: a slice that its
  quotes do not hold can be beyond repair."""
  t0 = time.perf_counter()
  t = t.sort_values(["T", "k"])
  T, k, iv, err = t[["T", "k", "mid_iv", "err"]].to_numpy().T
  times, count = np.unique(T, return_counts=True)
  level = np.sqrt(_central(T, k, T * iv**2))
  times, level = times[count >= 5], level[count >= 5]
  family = Clamped(coverage_grid(np.c_[T, k, iv]))
  bend = family.at(np.array(family.knots), second=True)[2]
  rough = np.sqrt(penalty) * bend
  rows, metric = [], []
  for u, a in zip(times, level):
    q = u == T
    f, sd = u * iv[q] ** 2 / a**2, 2 * u * iv[q] * err[q] / a**2
    A = np.r_[family.at(k[q] / a)[0] / sd[:, None], rough]
    y = np.r_[f / sd, np.zeros(len(rough))]
    rows.append([a, *np.linalg.lstsq(A, y)[0]])
    H = np.pad(A.T @ A, (1, 0))  # the levels are data: the repair holds them
    metric.append(H + 1e-9 * np.trace(H) * np.eye(len(H)))
  trace["fit_ms"] = 1e3 * (time.perf_counter() - t0)
  return build_surface(times, rows, family, np.array(metric), True, trace)


def cvi(t, trace, **options):
  """CVI as in its paper: the defaults of fit_cvi."""
  quotes = t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]]
  return fit_cvi(quotes, **options, trace=trace)


def cvi_optimized(t, trace, smoothing=SMOOTHING, term_sd=TERM_SD, **options):
  """CVI on LSCW's knots, with less smoothing and consecutive expiries tied."""
  t0 = time.perf_counter()
  knots = coverage_grid(t[["T", "k", "mid_iv"]])
  ms = 1e3 * (time.perf_counter() - t0)
  options |= dict(knots=knots, smoothing=smoothing, term_sd=term_sd)
  r = cvi(t, trace, **options)
  trace["fit_ms"] += ms
  return r


def anchored(run, t, trace):
  """run, a fit of CVI, with the volatility at the money of a first one as its
  anchor. With a few quotes per expiry, the default, interpolated between two
  of them, is off, and so are the shapes that the coupling ties."""
  first = cvi(t, {}).surface
  return run(t, trace, anchor=[first.iv(T, 0.0) for T in first.times])


def lscw(t, trace, **options):
  """LSCW with the defaults of fit_lscw."""
  rows = t[["T", "k", "mid_iv", "err"]].to_numpy()
  return fit_lscw(rows, **options, trace=trace)


@dataclass(frozen=True)
class Model:
  name: str
  run: Callable[..., Any]  # (training quotes, trace) -> the library's result

  def fit(self, prep):
    """The trace of the fit (smileforge.build_surface) with the time of the
    whole call (ms), the certified `surface`, and `refused`: "", or the check
    that refuses the fit, after its repair if it came to that. A refused fit
    has no surface, and is not scored at any stage."""
    t = _train(prep)
    trace: dict[str, Any] = {"refused": ""}
    t0 = time.perf_counter()
    try:
      trace["surface"] = self.run(t, trace).surface
    except (ValueError, FloatingPointError) as e:
      name = f"{type(e).__name__}: {e}"
      trace["refused"] = e.check if isinstance(e, Rejected) else name
    trace["ms"] = 1e3 * (time.perf_counter() - t0)
    return trace


def default():
  return [
    Model("P-splines", p_splines),
    Model("CVI", cvi),
    Model("CVI-optimized", cvi_optimized),
    Model("LSCW", lscw),
  ]


def tuning():
  """The candidates of the settings' rule, named FIT/SETTING. The first one of
  each fit is the reference of the others."""
  out = [
    Model(f"P-splines/{x}", partial(p_splines, penalty=x))
    for x in (1, 0.1, 0.3, 3, 10)
  ]
  scales = 1, 0.25, 0.5, 2
  for x in (0.005, 0.05, 0.0005):
    for s in scales:
      run = partial(cvi_optimized, smoothing=x, term_sd=s)
      out.append(Model(f"CVI-optimized/{x}/{s}", run))
  for x in (0.7, 0.35, 0.5, 1):
    for s in scales:
      run = partial(lscw, roughness_sd=x, term_sd=s)
      out.append(Model(f"LSCW/{x}/{s}", run))
  return out


def squared():
  """LSCW with a squared loss, to see what its robust loss brings."""
  return [Model("LSCW-squared", partial(lscw, huber=1e9))]


def _alone(run, t, trace):
  """A fit whose slices are repaired without its metric."""
  try:
    run(t, trace)
  except Rejected:  # after its own repair, which does not count here
    if "fitted" not in trace:
      raise
  known = trace["times"], trace["fitted"], trace["family"]
  return build_surface(*known, None, run is not lscw, trace)


def slices():
  """The four fits, repaired as if only their slices were known."""
  return [Model(f"{m.name}/slices", partial(_alone, m.run)) for m in default()]


SPECS = {
  "default": default,
  "tuning": tuning,
  "squared": squared,
  "slices": slices,
}


def build_models(spec="default"):
  """The models of a spec, or of a comma list of names from all of them."""
  if spec in SPECS:
    return SPECS[spec]()
  pool = {m.name: m for make in SPECS.values() for m in make()}
  return [pool[name] for name in spec.split(",")]
