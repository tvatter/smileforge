"""How far a half-spread of noise moves the curvature of a slice, against the
room that the density leaves. python -m experiments.why.noise KEY ARM ...

For each expiry, the standard deviation of w''(k) = f''(z) given the quotes
(errors of one half-spread) and the penalties of the fit, coupling included,
and 2 g, the fall of w'' that the density allows. Medians over expiries of
the median and largest value, inside the quotes and between the last quotes
and the end knots."""

import sys
from itertools import pairwise

import numpy as np

from ..benchmark.diagnose import gj, variance
from .arms import arms, name_of
from .engine import metric
from .run import _prep, run_fit


def ratios(prep, f):
  H, C, s = metric(f, "hessian")
  n, d = f.x.shape
  M = np.zeros((n, d, n, d))
  for i in range(n):
    M[i, :, i] += H[i]
    if i + 1 < n:
      M[i, :, i] += s[i] ** 2 * C[i]
      M[i + 1, :, i + 1] += s[i + 1] ** 2 * C[i]
      M[i, :, i + 1] = M[i + 1, :, i] = -s[i] * s[i + 1] * C[i]
  V = np.linalg.inv(M.reshape(n * d, n * d)).reshape(n, d, n, d)
  fam, w = f.family, variance(f.family, f.rows)
  t = prep.t[prep.train]
  z = np.array(fam.knots)
  g = np.concatenate(
    [np.linspace(l + 1e-9, r - 1e-9, 21) for l, r in pairwise(z)]
  )
  B2 = fam.at(g, second=True)[2]
  out = []
  for i, a in enumerate(f.rows[:, 0]):
    sd = np.sqrt(np.einsum("ij,jk,ik->i", B2, V[i, 1:, i, 1:], B2))
    G = gj(a * g, *w(i, a * g))
    k = t[t["T"] == f.times[i]].k
    q = (a * g >= k.min()) & (a * g <= k.max())
    row = []
    for m in (q, ~q):
      row += [np.median(sd[m]), sd[m].max()] if m.any() else [np.nan] * 2
    row += [np.nanmin(G[q])]
    out.append(row)
  return np.array(out)


def main(key, names):
  pool = {name_of(s): s for s, _ in arms()}
  _, prep = _prep(key)
  print("arm: sd of w'' in quotes (median, max), outside; min g in quotes")
  for n in names:
    r = ratios(prep, run_fit(pool[n], prep))
    print(f"{n:24s}", np.round(np.nanmedian(r, axis=0), 4), end="  ")
    print("first, last", np.round(r[0, :2], 3), np.round(r[-1, :2], 3))


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2:])
