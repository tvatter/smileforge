"""Shapes across expiries: how alike, how they nest, and how much of the knot
range has no quotes. python -m experiments.why.shapes PICKLE [ARM ...]"""

import pickle
import sys

import numpy as np

from .run import _prep


def stats(key, state):
  """Medians over consecutive expiries of one snapshot."""
  _, prep = _prep(key)
  fam, x, T = state["family"], state["fitted"], state["times"]
  a = np.exp(x[:, 0])
  t = prep.t[prep.train]
  z = np.array(fam.knots)

  def f(i, z):
    return fam.constant + fam.at(z)[0] @ x[i, 1:]

  def d(i, z):
    return fam.at(z)[1] @ x[i, 1:]

  own = np.sqrt([a[i] ** 2 * f(i, np.zeros(1))[0] for i in range(len(a))])
  empty = cells = 0
  same_z, same_k, need, have = [], [], [], []
  grid = np.linspace(-2, 1.5, 36)
  for i in range(len(a)):
    k = t[t["T"] == T[i]].k.to_numpy()
    n = np.histogram(k / a[i], z)[0]
    empty += int((n == 0).sum())
    cells += len(n)
    if i + 1 == len(a):
      continue
    # The same smile function at the same z, or at the same k, relative to
    # the ATM variance of its expiry.
    u = f(i, grid * own[i] / a[i]) * (a[i] / own[i]) ** 2
    v = f(i + 1, grid * own[i + 1] / a[i + 1]) * (a[i + 1] / own[i + 1]) ** 2
    s = f(i + 1, grid * own[i] / a[i + 1]) * (a[i + 1] / own[i + 1]) ** 2
    same_z.append(np.abs(v - u).max())
    same_k.append(np.abs(s - u).max())
    # Calendar order to first order: f+ - f >= -delta (2 f - z f').
    g = np.linspace(z[0], z[-1], 400)
    delta = np.log(a[i + 1] / a[i])
    room = delta * (2 * f(i, g) - g * d(i, g))
    need.append(np.median(-(f(i + 1, g) - f(i, g)) / room))
    have.append(((f(i + 1, g) - f(i, g)) < -room).mean())
  return dict(
    empty=empty / cells,
    same_z=np.median(same_z),
    same_k=np.median(same_k),
    crossed=np.mean(have),
    dlog=np.median(np.diff(np.log(own))),
    shape_sd=np.std(x[:, 1:], axis=0).max(),
  )


def main(path, names):
  with open(path, "rb") as fh:
    kept = pickle.load(fh)
  for n in names or ["lscw"]:
    r = [stats(k, v[n]) for k, v in kept.items() if n in v]
    line = {c: round(float(np.median([q[c] for q in r])), 4) for c in r[0]}
    print(n, len(r), line)


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2:])
