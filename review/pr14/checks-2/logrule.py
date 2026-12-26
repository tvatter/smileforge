"""A condition under which averages of log V along rays are free of butterfly
arbitrage, and how often market smiles satisfy it.

With h = 1 - k V'/V, condition (C) is V^2 <= 8 h / (h^2 - 2 h + 3) where h >= 1
and V^2 <= 4 exp(1 - 1/h) where h <= 1. On rays that meet both smiles on
straight wings, (W) is (v t)^2 / 4 + max t_i^2 <= 1 with t_i = v_i'/v_i, t the
average of the t_i and v that of the rule."""

# ruff: noqa: E402  (the threads have to be set before NumPy loads)
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ[name] = "1"
import sys
from itertools import pairwise

import numpy as np
from experiments.benchmark import rules_run as run
from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from experiments.benchmark.splits import between

WEIGHTS = np.arange(1, 20) / 20


def bound(h):
  return np.where(
    h >= 1, 8 * h / (h * h - 2 * h + 3), 4 * np.exp(1 - 1 / np.minimum(h, 1))
  )


def ends(q):
  z = np.asarray(q.family.knots, float) * q.a
  return z[0], z[-1]


def meet(q, y):
  """Volatility, slope and half of (V^2)'' on the rays y."""
  a, b = np.where(y < 0, -400.0, 0.0), np.where(y < 0, 0.0, 400.0)
  for _ in range(70):
    m = (a + b) / 2
    up = m < y * q(m)[0]
    a, b = np.where(up, m, a), np.where(up, b, m)
  k = (a + b) / 2
  v, p, c = q(k, second=True)
  return v, v * p / (1 - k * p / v), p * p + v * c


def pair(lo, hi):
  """The largest, over the rays, of the smaller of the two left sides over
  their bounds: at most 1 if every ray has (C) for both smiles or (W)."""
  worst = 0.0
  for side in (0, 1):
    reach = max(
      abs(ends(q)[side] / q(np.array([ends(q)[side]]))[0][0]) for q in (lo, hi)
    )
    s = 2 * side - 1
    y = (
      s * np.r_[np.linspace(1e-6, reach, 600), reach * np.geomspace(1, 50, 200)]
    )
    v, t, near, curved = [], [], np.zeros(len(y)), np.ones(len(y), bool)
    for q in (lo, hi):
      a, b, c = meet(q, y)
      v.append(a)
      t.append(b / a)
      near = np.maximum(near, a**2 / bound(1 / (1 + y * t[-1])))
      curved &= (c >= -1e-9) & (s * t[-1] >= -1e-12)
    far = np.zeros(len(y))
    for u in WEIGHTS:
      x = v[0] ** (1 - u) * v[1] ** u * ((1 - u) * t[0] + u * t[1])
      far = np.maximum(far, x**2 / 4 + np.maximum(t[0] ** 2, t[1] ** 2))
    worst = max(worst, np.minimum(near, np.where(curved, far, np.inf)).max())
  return worst


if __name__ == "__main__":
  name, step = sys.argv[1], int(sys.argv[2])
  out = []
  for key in keys(name)[::step]:
    market = load(key)
    prep = prepare(market, np.ones(len(market.groups), bool))
    q = _train(prep)
    n = q.groupby("e").size()
    e = n.index[n >= run.MIN_QUOTES].to_numpy()
    tau = next(iter(run.clocks(market).values()))[e]
    month = run.monthlies(market)
    designs = {"all": (np.arange(len(e)), 0)}
    designs |= between(prep.T[e], month[e] if month is not None else None)
    for design, (kept, _) in designs.items():
      x = q[q.e.isin(e[kept])]
      times = x.e.map(dict(zip(e, tau))).to_numpy()
      try:
        s, *_ = run.smiles_of("lscw", x, times)
      except (ValueError, ArithmeticError):
        continue
      out += [(design, pair(a, b)) for a, b in pairwise(s)]
  for design in dict.fromkeys(x[0] for x in out):
    a = np.array([x[1] for x in out if x[0] == design])
    ok = a <= 1
    print(
      f"{name} {design}: every ray has (C) or (W) for {ok.sum()} of {len(a)}"
      f" pairs; largest {a.max():.2f} of the bound",
      flush=True,
    )
