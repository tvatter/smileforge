# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Two events in a row break the usual rule, and averages along rays survive.

Proposition 6.4 covers one independent event after a flat smile. Here the
first smile already contains an event: 2% of volatility and a fall of 31.3%
with probability 6% (a rise of 2% otherwise). The second smile adds 1.5% of
volatility and a second independent event, a rise of 12% with probability 40%
or a fall of 8%. Both laws are mixtures of lognormals with mean one and the
second is the first times an independent factor, so the smiles are ordered
and free of arbitrage. Everything is computed from the two laws in 30 digits;
the density of an average is read from Durrleman's g and again from the prices
of a butterfly.
"""

from mpmath import e, erfc, exp, findroot, log, mp, mpf, nstr, pi, sqrt

mp.dps = 30


def ncdf(x):
  return erfc(-x / sqrt(2)) / 2


def npdf(x):
  return exp(-x * x / 2) / sqrt(2 * pi)


def black(k, v):
  return ncdf(-k / v + v / 2) - e**k * ncdf(-k / v - v / 2)


def event(p, up):
  """A rise by the factor `up` with probability p, a fall otherwise."""
  p, up = mpf(p), mpf(up)
  return [(p, log(up)), (1 - p, log((1 - p * up) / (1 - p)))]


FIRST = event("0.94", "1.02")
SECOND = event("0.4", "1.12")
LAWS = (
  (FIRST, mpf("0.02")),
  (
    [(p * q, m + n) for p, m in FIRST for q, n in SECOND],
    sqrt(mpf("0.02") ** 2 + mpf("0.015") ** 2),
  ),
)


def jet(law, k):
  """V, V' and V'' of a law at the log strike k, from its digital and
  density."""
  atoms, s = law
  call = sum(p * e**m * black(k - m, s) for p, m in atoms)
  # On the logarithm of the price, which is nearly linear in 1 / V^2 far out.
  V = 1 / sqrt(
    findroot(
      lambda x: log(black(k, 1 / sqrt(x)) / call),
      (mpf(4), mpf(4000)),
      solver="illinois",
      tol=mpf(10) ** -27,
      verify=False,
      maxsteps=200,
    )
  )
  d2 = -k / V - V / 2
  digital = sum(p * ncdf(-(k - m) / s - s / 2) for p, m in atoms)
  density = sum(p * npdf((k - m) / s + s / 2) for p, m in atoms) / s
  V1 = (ncdf(d2) - digital) / npdf(d2)
  g = V * density / npdf(d2)
  return V, V1, (g - (1 - k * V1 / V) ** 2 + (V * V1 / 2) ** 2) / V


def durrleman(k, V, V1, V2):
  return (1 - k * V1 / V) ** 2 - (V * V1 / 2) ** 2 + V * V2


def mean(a, b, u, n):
  """The average with the weight u of V^n, with two derivatives."""
  X = [
    (v**n, n * v ** (n - 1) * p, n * v ** (n - 2) * (v * q + (n - 1) * p * p))
    for v, p, q in (a, b)
  ]
  x, x1, x2 = ((1 - u) * s + u * t for s, t in zip(*X))
  v = x ** (mpf(1) / n)
  p = x1 / (n * v ** (n - 1))
  return v, p, x2 / (n * v ** (n - 1)) - (n - 1) * p * p / v


def at_strike(k, u, n):
  jets = [jet(law, k) for law in LAWS]
  v = mean(*jets, u, n)
  return k, v[0], durrleman(k, *v)


def on_ray(y, u, n):
  """The average on the ray y: its log strike, volatility and g."""
  jets = []
  for law in LAWS:
    k = findroot(
      lambda k, law=law: k - y * jet(law, k)[0],
      (mpf(-3), mpf(2)),
      solver="illinois",
      tol=mpf(10) ** -24,
      verify=False,
      maxsteps=200,
    )
    V, V1, V2 = jet(law, k)
    J = V / (1 - k * V1 / V)
    p = V1 * J
    q = durrleman(k, V, V1, V2) * J**3 / V**2
    jets.append((V, p, q - J * (1 - p * p / 4) + 2 * p * p / V))
  v, p, q = mean(*jets, u, n)
  J = v + y * p
  return y * v, v, v**2 * (J * (1 - p * p / 4) - 2 * p * p / v + q) / J**3


def least(rule, grid, u, n):
  """The least g on a grid that is refined twice around the minimum."""
  step = grid[1] - grid[0]
  for _ in range(3):
    best = min(grid, key=lambda x: rule(x, u, n)[2])
    step /= 10
    grid = [best + i * step for i in range(-10, 11)]
  return min((rule(x, u, n) for x in grid), key=lambda r: r[2])


def butterfly(k, u, n):
  """Price of the butterfly around the strike e^k, over its middle price."""
  h = mpf("0.002")
  (a, x), (b, y), (c, z) = (
    (e**t, black(t, at_strike(t, u, n)[1])) for t in (k - h, k, k + h)
  )
  w = (c - b) / (c - a)
  return (w * x + (1 - w) * z - y) / y


if __name__ == "__main__":
  assert all(abs(sum(p * e**m for p, m in a) - 1) < 1e-30 for a, _ in LAWS)
  half = mpf(1) / 2
  V0, V1 = (jet(law, mpf(0))[0] for law in LAWS)
  print("total volatility at the money", nstr(V0, 4), "and", nstr(V1, 4))
  strikes = [mpf(i) / 100 for i in range(-50, 21)]
  rays = [mpf(i) / 10 for i in range(-35, 31)]
  for n in (2, 1):
    k, v, g = least(at_strike, strikes, half, n)
    value = butterfly(k, half, n)
    assert g < 0
    assert value < 0
    print(
      f"V^{n} at equal strike: least g {nstr(g, 4)} at K = {nstr(e**k, 4)};",
      f"butterfly {nstr(value, 3)} of the price in the middle",
    )
    k, v, g = least(on_ray, rays, half, n)
    assert g > 0
    print(f"V^{n} along rays: least g {nstr(g, 4)} at K = {nstr(e**k, 4)}")
