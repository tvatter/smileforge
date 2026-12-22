"""Certified refinement of a surface in time.

Between two fitted expiries, `Surface` blends normalized calls with one weight
for all strikes. That is arbitrage-free, but it mixes two terminal laws, and
when the expiries are far apart the mixture has fatter wings than either
smile. `refine` inserts slices inside each gap so that the blend only spans
short sub-gaps, and certifies the refined surface as a whole.
"""

from dataclasses import dataclass

import numpy as np

from .exact import Rejected
from .surface import Surface, basis


@dataclass(frozen=True)
class Refined:
  surface: Surface  # certified, with the inserted slices
  expiries: tuple  # the fitted expiries, unchanged
  # Gaps i, between expiries[i] and expiries[i+1], left on the plain blend.
  rejected: tuple


def refine(surface, slices=4):
  """Insert `slices` certified slices between each pair of fitted expiries.

  In each gap, ATM total variance a^2 and the shape coefficients are linear in
  time. Because a is concave in time, linear shapes alone can make an outward
  wing slope in k bulge past a tied neighbor and fail tail order. The shape
  is therefore corrected so that both outward slopes in k are linear in time:
  the least change of f on the knot range, weighted towards the center,
  subject to those two linear constraints (the shape parameters are
  basis-function weights, not knot values, so they cannot be edited one by one).

  The refined surface is certified as a whole. If it is rejected, each gap is
  checked on its own (its inserted slices and their adjacent pairs); a gap
  that fails keeps the plain blend and is reported in `rejected`. Slices at
  the fitted expiries are unchanged.
  """
  if slices < 0 or int(slices) != slices:
    raise ValueError("slices must be a nonnegative integer")
  t, P, g = np.array(surface.times), np.array(surface.parameters), surface.grid
  if slices == 0 or len(t) < 2:
    return Refined(surface, surface.times, ())
  B = basis(g)

  def at(z):
    return B.at(np.array([float(z)]))[0][0]

  # Outward wing slopes of f in z, linear in the shape coefficients; in k they
  # are these divided by a. Tail order needs them nondecreasing in time.
  G = np.array([at(g[0] - 1) - at(g[0]), at(g[-1] + 1) - at(g[-1])])
  z = np.linspace(g[0], g[-1], 81)
  H = B.at(z)[0] * np.sqrt(np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3)[:, None]
  Mi = np.linalg.inv(H.T @ H + 1e-10 * np.eye(H.shape[1]))
  K = Mi @ G.T @ np.linalg.inv(G @ Mi @ G.T)
  u = np.arange(1, slices + 1) / (slices + 1)

  def inserted(i):
    a = np.sqrt((1 - u) * P[i, 0] ** 2 + u * P[i + 1, 0] ** 2)
    shape = (1 - u)[:, None] * P[i, 1:] + u[:, None] * P[i + 1, 1:]
    target = (
      (1 - u)[:, None] * P[i, 0] * (G @ P[i, 1:])
      + u[:, None] * P[i + 1, 0] * (G @ P[i + 1, 1:])
    ) / a[:, None]
    shape += (target - shape @ G.T) @ K.T
    return t[i] + u * (t[i + 1] - t[i]), np.c_[a, shape]

  def build(gaps):
    T, Q = [t[:1]], [P[:1]]
    for i in range(len(t) - 1):
      if i in gaps:
        ti, qi = inserted(i)
        T.append(ti), Q.append(qi)
      T.append(t[i + 1 : i + 2]), Q.append(P[i + 1 : i + 2])
    return Surface(
      tuple(np.concatenate(T)), tuple(map(tuple, np.concatenate(Q))), g
    )

  gaps = set(range(len(t) - 1))
  try:
    return Refined(build(gaps), surface.times, ())
  except Rejected:
    pass
  ok = set()
  for i in sorted(gaps):
    ti, qi = inserted(i)
    try:
      Surface(
        (t[i], *ti, t[i + 1]),
        tuple(map(tuple, np.r_[P[i : i + 1], qi, P[i + 1 : i + 2]])),
        g,
      )
      ok.add(i)
    except Rejected:
      pass
  return Refined(build(ok), surface.times, tuple(sorted(gaps - ok)))
