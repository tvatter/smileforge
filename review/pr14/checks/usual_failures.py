"""How often does the usual rule fail on market smiles? The least g of the
averages of V^2 at equal strike over every gap of the LSCW fits."""

# ruff: noqa: E402  (the threads have to be set before NumPy loads)
import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ[v] = "1"
import itertools
import sys

import numpy as np
from experiments.benchmark.rules import Smile
from experiments.benchmark.rules_run import MIN_QUOTES, clocks

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from experiments.benchmark.splits import between
from smileforge import fit_lscw

WEIGHTS = np.arange(1, 20) / 20


def least(lo, hi):
  """The least g over the weights and a dense grid of strikes, both knots
  and both wings, and the strike in standard deviations where it is."""
  ks = []
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    far = np.geomspace(1, 60, 160)
    z = np.r_[np.linspace(z[0], z[-1], 1601), z - 1e-9, z + 1e-9]
    ks.append(q.a * np.r_[z, z[0] * far, q.family.knots[-1] * far])
  k = np.unique(np.concatenate(ks))
  k = k[np.abs(k) > 1e-12]
  jets = []
  for q in (lo, hi):
    v, p, c = q(k, second=True)
    jets.append((v * v, 2 * v * p, 2 * (p * p + v * c)))
  best = np.inf, 0.0
  for u in WEIGHTS:
    w, w1, w2 = ((1 - u) * a + u * b for a, b in zip(*jets))
    g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2
    i = g.argmin()
    best = min(best, (float(g[i]), float(k[i] / np.sqrt(w[i]))))
  return best


def day(key):
  market = load(key)
  prep = prepare(market, np.ones(len(market.groups), bool))
  t = _train(prep)
  count = t.groupby("e").size()
  e = count.index[count >= MIN_QUOTES].to_numpy()
  tau = next(iter(clocks(market).values()))[e]
  designs = {"all": np.arange(len(e))}
  designs |= {n: kept for n, (kept, _) in between(prep.T[e]).items()}
  out = []
  for name, kept in designs.items():
    q = t[t.e.isin(e[kept])]
    times = dict(zip(e, tau))
    times = q.e.map(times).to_numpy()
    scale = np.sqrt(q["T"].to_numpy() / times)[:, None]
    x = np.c_[times, q.k, q[["mid_iv", "err"]].to_numpy() * scale]
    r = fit_lscw(x)
    s = [Smile(r.fitted.family, p) for p in r.fitted.parameters]
    out += [(name, key[-23:-8], *least(a, b)) for a, b in itertools.pairwise(s)]
  return out


if __name__ == "__main__":
  name, step = sys.argv[1], int(sys.argv[2])
  rows = [r for key in keys(name)[::step] for r in day(key)]
  for design in dict.fromkeys(r[0] for r in rows):
    g = [r[2:] for r in rows if r[0] == design]
    bad = [x for x in g if x[0] < -1e-9]
    print(
      f"{name} {design}: {len(bad)} of {len(g)} gaps with a negative density,"
      f" least g {min(g)[0]:.4f} at {min(g)[1]:.1f} standard deviations"
    )
