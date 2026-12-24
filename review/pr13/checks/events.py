"""Linear total variance across a scheduled event: before it a lognormal law of standard deviation v0, after it a
two-point jump times a lognormal of standard deviation v1 >= v0. Both smiles are exactly free of arbitrage and in
calendar order. Slopes and density factors come from the laws, not from finite differences. For each jump: does
the condition on the two slices hold, and is any smile in between really arbitraged?"""

import warnings

import numpy as np
from scipy.special import log_ndtr, ndtr

warnings.filterwarnings("ignore")
U = np.linspace(0, 1, 201)[1:-1]


def otm(k, w):  # out-of-the-money normalized price: call for k >= 0, else put
  s = np.sqrt(w)
  d = -k / s + s / 2
  sign = np.where(k >= 0, 1, -1)
  return sign * (ndtr(sign * d) - np.exp(k) * ndtr(sign * (d - s)))


def smile(k, v, jumps, probs):
  """w, w', g of the law of J exp(v Z - v^2 / 2), E J = 1."""
  price = np.zeros_like(k)
  tail = np.zeros_like(k)  # P(X > e^k) for k >= 0, else P(X < e^k)
  density = np.zeros_like(k)  # of log X
  sign = np.where(k >= 0, 1, -1)
  for j, p in zip(jumps, probs):
    x = k - np.log(j)
    d = -x / v + v / 2
    price += p * sign * (j * ndtr(sign * d) - np.exp(k) * ndtr(sign * (d - v)))
    tail += p * ndtr(sign * (d - v))
    density += p * np.exp(-((d - v) ** 2) / 2) / (v * np.sqrt(2 * np.pi))
  lo, hi = np.full_like(k, 1e-8), np.full_like(k, 4.0)
  for _ in range(80):
    mid = (lo + hi) / 2
    up = otm(k, mid) < price
    lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
  w = (lo + hi) / 2
  s = np.sqrt(w)
  d1 = -k / s + s / 2
  d2 = d1 - s
  # dC/dk at fixed law is -e^k P(X > e^k); Black's is -e^k N(d2) at fixed w.
  vega = np.exp(-(d1**2) / 2) / np.sqrt(2 * np.pi) / (2 * s)  # dC/dw
  slope = np.exp(k) * sign * (ndtr(sign * d2) - tail) / vega
  g = density * np.sqrt(2 * np.pi * w) * np.exp(d2**2 / 2)
  return w, slope, g


def gap(k, a, b):
  """max of beta / (sqrt(r g0) + sqrt(g1))^2, and min over u of g_u, from the exact identity."""
  (w0, p0, g0), (w1, p1, g1) = a, b
  h0, h1 = 1 - k * p0 / (2 * w0), 1 - k * p1 / (2 * w1)
  r = w1 / w0
  beta = (r - 1) * np.maximum(h0**2 - h1**2, 0) + r * (h0 - h1) ** 2
  ratio = np.max(beta / (np.sqrt(r * g0) + np.sqrt(g1)) ** 2)
  u = U[:, None]
  w = (1 - u) * w0 + u * w1
  B = (w1 - w0) / w * (h1**2 - h0**2) + (p1 - p0) ** 2 / 16
  B += (p0 * w1 - p1 * w0) ** 2 / (4 * w0 * w1 * w) * (1 - k**2 / w)
  G = (1 - u) * g0 + u * g1 + u * (1 - u) * B
  i = np.unravel_index(np.argmin(G), G.shape)
  return ratio, G[i], U[i[0]], k[i[1]]


if __name__ == "__main__":
  for name, up in (("symmetric jump", 0.5), ("down 1 in 5", 0.8)):
    print(name)
    for v0, v1 in ((0.01, 0.015), (0.01, 0.03), (0.02, 0.03), (0.04, 0.05)):
      line = []
      for J in (0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2):
        # moves of size J on average, mean one
        a, b = (1 + J, 1 - J) if up == 0.5 else (1 + J / 2, 1 - 2 * J)
        jumps, probs = (a, b), (up, 1 - up)
        s = np.sqrt(v1**2 + up * np.log(a) ** 2 + (1 - up) * np.log(b) ** 2)
        k = np.linspace(-5 * s, 5 * s, 4001) + 1e-9
        x = smile(k, v0, (1.0,), (1.0,))
        y = smile(k, v1, jumps, probs)
        good = np.isfinite(y[2]) & (otm(k, y[0]) > 1e-13)
        x, y = [[c[good] for c in z] for z in (x, y)]
        # before the event the smile is flat and the density factor is one
        x = (
          np.full(good.sum(), v0**2),
          np.zeros(good.sum()),
          np.ones(good.sum()),
        )
        ratio, low, u, at = gap(k[good], x, y)
        line.append(f"{J:.2f}: {ratio:5.2f} {low:+.3f}")
      print(f"  v0={v0} v1={v1} |", " | ".join(line))

  # Two events in a row: random laws, each a two-point jump of mean one times a lognormal.
  rng = np.random.default_rng(1)
  n = holds = fails = both = 0
  while n < 5000:
    v0 = np.exp(rng.uniform(np.log(0.005), np.log(0.08)))
    v1 = v0 * np.sqrt(1 + np.exp(rng.uniform(-4, 2)))
    (p, q), (s0, s1) = rng.uniform(0.05, 0.95, 2), rng.uniform(0, 0.2, 2)
    a, b = 1 + s0 * np.sqrt((1 - p) / p), 1 - s0 * np.sqrt(p / (1 - p))
    c, d = 1 + s1 * np.sqrt((1 - q) / q), 1 - s1 * np.sqrt(q / (1 - q))
    if min(b, d) <= 0.2:
      continue
    s = np.sqrt(v1**2 + s0**2 + s1**2)
    k = np.linspace(-4 * s, 4 * s, 1601) + 1e-9
    x = smile(k, v0, (a, b), (p, 1 - p))
    y = smile(
      k,
      v1,
      (a * c, a * d, b * c, b * d),
      (p * q, p * (1 - q), (1 - p) * q, (1 - p) * (1 - q)),
    )
    good = np.isfinite(sum(x) + sum(y)) & (y[0] > x[0] * (1 + 1e-9))
    good &= (otm(k, x[0]) > 1e-12) & (otm(k, y[0]) > 1e-12)
    i = np.argmin(abs(k))
    if not good[i]:
      continue
    bad = np.flatnonzero(~good)  # the block of usable strikes around the money
    lo = max(bad[bad < i], default=-1) + 1
    hi = min(bad[bad > i], default=len(k))
    ratio, low, _, _ = gap(
      k[lo:hi], [z[lo:hi] for z in x], [z[lo:hi] for z in y]
    )
    n += 1
    holds += ratio < 1
    fails += low < -1e-3
    both += (ratio < 1) & (low < -1e-3)
  print(
    f"two events: {n} pairs, condition holds {holds}, arbitrage between {fails}, both {both}"
  )
