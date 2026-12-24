"""A floating-point filter in front of the certificate of linear total variance (certify_gaps of pull request
12): accept a merged cell when every tensor Bernstein coefficient of 16 w^2 g, of degree 4 in time and 10 in
strike, exceeds a bound on its rounding error, else leave the cell to exact arithmetic. The two wings of a gap
are left to exact arithmetic as well, which is cheap.

The bound is 1,024 units of 2^-53 times the same expression in absolute values. It has to cover the rounding
of the breakpoints a z_j too. That is argued here by counting, not proven."""

import numpy as np
from float_filter import W, conv, mats, pad

GAMMA = 1024 * 2.0**-53


def _tensor(C, z, constant, P, sign):
  """The coefficients (gaps, cells, 5, 11), or with sign=1 their magnitudes."""
  m, n = len(P), len(z) - 1
  h, a = np.diff(z), P[:, 0]
  p = (P[:, 1:] @ C.T).reshape(m, n, 4).copy()
  if sign > 0:
    p = (abs(P[:, 1:]) @ abs(C.T)).reshape(m, n, 4).copy()
  p[..., 0] += constant
  pw = np.zeros((m, n + 2, 4))  # with the two affine wings
  pw[:, 1:-1] = p
  pw[:, 0, :2] = p[:, 0, :2]
  pw[:, -1, 0] = p[:, -1].sum(-1)
  pw[:, -1, 1] = p[:, -1] @ np.array([0, 1, 2, 3.0])
  base = np.r_[z[0], z]
  wid = np.r_[h[0], h, h[-1]]
  k = np.sort(np.concatenate([a[:-1, None] * z, a[1:, None] * z], 1), 1)
  l, r = k[:, :-1], k[:, 1:]
  mid = (l + r) / 2

  def local(i0):
    ai = a[i0, None]
    j = np.stack([np.searchsorted(z, x, side="right") for x in mid / ai])
    c = np.take_along_axis(pw[i0], j[..., None], 1)
    if sign > 0:
      x = (abs(l) / ai + abs(base[j])) / wid[j]
    else:
      x = (l / ai - base[j]) / wid[j]
    d = (r - l) / (ai * wid[j])
    c0, c1, c2, c3 = np.moveaxis(c, -1, 0)
    return ai[..., None] ** 2 * np.stack(
      [
        ((c3 * x + c2) * x + c1) * x + c0,
        ((3 * c3 * x + 2 * c2) * x + c1) * d,
        (3 * c3 * x + c2) * d * d,
        c3 * d**3,
      ],
      -1,
    )

  A, B = local(np.arange(m - 1)), local(np.arange(1, m))
  d = (r - l)[..., None]
  w = [A, B + sign * A]
  w1 = [x[..., 1:] * np.array([1, 2, 3.0]) for x in w]
  w2 = [x[..., 1:] * np.array([1, 2.0]) for x in w1]
  kt = np.stack([abs(l) if sign > 0 else l, r - l], -1)
  H = [2 * d * x + sign * conv(kt, y) for x, y in zip(w, w1)]

  def mul(p, q, deg):
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
      for j, y in enumerate(q):
        out[i + j] = out[i + j] + conv(x, y)
    return [pad(x, deg + 1) for x in out]

  HH, WW, SS = mul(H, H, 10), mul(w, w, 6), mul(w1, w1, 4)
  V = [x + y for x, y in zip([4 * pad(x, 7) for x in w] + [0], WW)]
  Q = np.stack(
    [
      4 * x + sign * y + 8 * v
      for x, y, v in zip([*HH, 0, 0], mul(V, SS, 10), [*mul(WW, w2, 10), 0])
    ],
    -2,
  )
  return np.einsum("ij,gcjt->gcit", W(4), Q @ W(10).T), r > l


def cells_ok(family, P):
  """(gaps, cells) mask of the merged cells proven in floating point."""
  C, z = mats(family)
  value, real = _tensor(C, z, family.constant, P, -1)
  size, _ = _tensor(C, z, family.constant, P, 1)
  return (value > GAMMA * size).all((-1, -2)) | ~real
