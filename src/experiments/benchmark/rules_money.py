"""What the choice of the rule between two expiries is worth in money.

At every expiry hidden from a fit, as in rules_run.py, the rules price four
products from the two fitted neighbors, in percentage points:

- digital: a call spread between the two quoted strikes around k = z V(0),
  z = -1, 0, 1, per unit of its width;
- variance: a variance swap, from the strip of the quoted out-of-the-money
  options, as a volatility;
- forward: an at-the-money call that starts at the hidden expiry and ends at
  the next kept one, under the local volatility of the rule's surface, as a
  volatility (RULES_FORWARD only, as it needs the surface up to that date);
- local: this local volatility at k = z V(0), z = -2, ..., 2.

V(0) is the total volatility at the money of the hidden expiry itself. The
market's own digitals and strips come from its quotes, with half their spread
(`half`). The other two products have no quotes: `half` is then that of the
hidden expiry's option closest to the money, in volatility.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.special import ndtr, ndtri

from smileforge import Rejected, fit_lscw

from . import black
from .models import _train
from .prep import premium, prepare
from .rules import RULES, Smile
from .rules_run import MIN_QUOTES, clocks, level_between
from .splits import between

RULES_FORWARD = ("rays", "strike", "blend")
DESIGNS = ("one-out", "thin-0.4")
LEVELS = ("linear", "power")
NODES, STEPS = 421, 32  # of the Markov chain in `transition`


def surface(rule, lo, hi, times, level):
  """The rule's out-of-the-money prices between the smiles lo and hi of the
  two clock times, as a function of a time and of log-strikes."""

  def price(t, k):
    u = (t - times[0]) / (times[1] - times[0])
    both = level_between(lo.atm**2, hi.atm**2, times, t)
    return RULES[rule](lo, hi, u, both[LEVELS.index(level)], k)

  return price


def one_side(price, t, k, put):
  """Prices at the strikes k, all of puts where `put`, all of calls elsewhere.
  Both solve the same equations, and each is precise on its own side."""
  o, gap = price(t, np.ravel(k)).reshape(np.shape(k)), np.expm1(k)
  return o + np.maximum(np.where(put, gap, -gap), 0)


def local_variance(price, t, k, atm, ends):
  """Dupire's formula at the time t and the strikes k, by differences."""
  h, e = atm / 500, min(t - ends[0], ends[1] - t) / 1000
  put = k < 0
  low, mid, high = one_side(price, t, k + h * np.c_[[-1, 0, 1]], put)
  time = one_side(price, t + e, k, put) - one_side(price, t - e, k, put)
  return time / e / ((low - 2 * mid + high) / h**2 - (high - low) / (2 * h))


def transition(price, times, k):
  """The law at times[0] and the transition matrix up to times[-1] of a Markov
  chain on the log-strikes k that has the surface's option prices at every
  node and every one of the `times`: a discrete local volatility.

  Each step is implicit (Andreasen and Huge, 2011): from a node, the chain
  moves to its neighbors at rates that keep it a martingale. A call struck at
  this node then grows by the rate up, times the width of the cell above,
  times the probability of the node at the end of the step."""
  K, put = np.exp(k), k < 0
  cell = np.diff(K)
  n = len(k)
  table = np.array([price(t, k) for t in times])
  gap = np.expm1(k)

  def side(i, shift):
    """Prices at the nodes i + shift, of the option out of the money at i."""
    at = gap[i + shift]
    own = np.where(put[i], at, -at)
    return table[:, i + shift] + np.maximum(own, 0)

  i = np.arange(1, n - 1)
  low, mid, high = (side(i, s) for s in (-1, 0, 1))
  law = (high - mid) / cell[1:] - (mid - low) / cell[:-1]
  if not (law > 0).all():
    raise FloatingPointError("A negative density on the grid")
  P = np.eye(n)
  for m in reversed(range(1, len(times))):
    up = (mid[m] - mid[m - 1]) / (law[m] * cell[1:])
    down = up * cell[1:] / cell[:-1]
    bands = np.zeros((3, n))
    bands[0, 2:], bands[2, :-2] = -up, -down
    bands[1] = 1
    bands[1, 1:-1] += up + down
    P = solve_banded((1, 1), bands, P)
  return law[0], P


def forward_start(price, ends, atm):
  """Total volatility of an at-the-money call that starts at the first of the
  `ends` and stops at the second. atm: V(0) at both."""
  k = atm[1] * np.linspace(-8, 6, NODES)
  k -= k[np.abs(k).argmin()]  # a node at the money
  times = np.linspace(*ends, STEPS + 1)
  pay = np.maximum(np.expm1(k[None] - k[:, None]), 0)

  def value(price):
    law, P = transition(price, times, k)
    return law @ (P * pay).sum(1)[1:-1] / law.sum()

  # The same scheme on flat smiles, where the answer is known, gives its bias.
  w = np.square(atm)

  def flat(t, k):
    s = (t - ends[0]) / (ends[1] - ends[0])
    return black.otm(k, (1 - s) * w[0] + s * w[1])

  exact = 2 * ndtr(np.sqrt(w[1] - w[0]) / 2) - 1
  return 2 * ndtri((1 + value(price) * exact / value(flat)) / 2)


def digital(k, o, i):
  """The call spread between the strikes i - 1 and i, per unit of width."""
  c = o[[i - 1, i]] + np.maximum(-np.expm1(k[[i - 1, i]]), 0)
  return (c[0] - c[1]) / (np.exp(k[i]) - np.exp(k[i - 1]))


def strip(k, o):
  """Total variance of the strip of out-of-the-money options at the k."""
  K = np.exp(k)
  width = np.gradient(K, np.arange(len(K)))
  return float(2 * np.sum(width / K**2 * o))


def price_expiry(prep, e, lo, hi, times, tau):
  """All products at the hidden expiry e, clock time tau, between the fitted
  smiles lo and hi of the two clock `times`."""
  t = prep.t
  idx = np.flatnonzero((t.e == e) & np.isfinite(t.mid_iv))
  idx = idx[np.argsort(t.k.to_numpy()[idx])]
  q, T = t.iloc[idx], prep.T[e]
  k = q.k.to_numpy()
  base = premium(prep, idx, np.zeros(len(idx)))
  bid, ask = ((q[c].to_numpy() - base) / prep.scale[e] for c in ("bid", "ask"))
  own = prep.sigma_star[e] * np.sqrt(T)
  spots = {z: int(np.searchsorted(k, z * own)) for z in (-1, 0, 1)}
  spots = {z: i for z, i in spots.items() if 0 < i < len(k)}
  z = np.arange(-2, 3)
  rows = []

  def add(rule, level, product, z, value, half=np.nan):
    x = dict(rule=rule, level=level, product=product, z=z)
    rows.append(dict(x, value=100 * value, half=100 * half))

  for s, i in spots.items():
    a, b = digital(k, bid, i), digital(k, ask, i)
    width = np.exp(k[i]) - np.exp(k[i - 1])
    half = (ask - bid)[[i - 1, i]].sum() / 2 / width
    add("market", "", "digital", s, (a + b) / 2, half)
  a, b = (np.sqrt(max(strip(k, o), 0) / T) for o in (bid, ask))
  mid = np.sqrt(strip(k, (bid + ask) / 2) / T)
  add("market", "", "variance", 0, mid, (b - a) / 2)
  near = q.iloc[int(np.abs(k).argmin())]
  add("market", "", "volatility", 0, near.mid_iv, near.err)

  for rule in RULES:
    for level in LEVELS:
      price = surface(rule, lo, hi, times, level)
      o = price(tau, k)
      for s, i in spots.items():
        add(rule, level, "digital", s, digital(k, o, i))
      add(rule, level, "variance", 0, np.sqrt(strip(k, o) / T))
      local = local_variance(price, tau, z * own, own, times)
      for s, v in zip(z.tolist(), local):
        add(rule, level, "local", s, np.sqrt(v))
      if rule in RULES_FORWARD:
        w = level_between(lo.atm**2, hi.atm**2, times, tau)
        atm = np.sqrt(w[LEVELS.index(level)]), hi.atm
        try:
          v = forward_start(price, (tau, times[1]), atm)
        except FloatingPointError:  # a negative density: no such chain
          v = np.nan
        add(rule, level, "forward", 0, v / np.sqrt(times[1] - tau))
  return rows


def money(market, key):
  """The rows of one snapshot: a hidden expiry, rule, level and product each.
  Leaves out what rules_run.score does: fits that the library rejects, and
  days on which two expiries fall at one time of the clock."""
  prep = prepare(market, np.ones(len(market.groups), bool))
  t = _train(prep)
  count = t.groupby("e").size()
  e = count.index[count >= MIN_QUOTES].to_numpy()
  T, tau = prep.T[e], next(iter(clocks(market).values()))[e]
  if (np.diff(tau) <= 0).any():
    print(f"{key}: two expiries at one time", flush=True)
    return []
  designs = between(T)
  rows = []
  for design in DESIGNS:
    if design not in designs:
      continue
    kept, held = designs[design]
    q = t[t.e.isin(e[kept])]
    times = pd.Series(tau, e).loc[q.e].to_numpy()
    scale = np.sqrt(q["T"].to_numpy() / times)[:, None]
    try:
      r = fit_lscw(np.c_[times, q.k, q[["mid_iv", "err"]].to_numpy() * scale])
    except Rejected as error:
      print(f"{key} {design}: {error}", flush=True)
      continue
    smiles = [Smile(r.fitted.family, p) for p in r.fitted.parameters]
    for (i, lo), (j, hi) in pairwise(zip(kept, smiles)):
      for h in held[(held > i) & (held < j)]:
        at = dict(snapshot=key, day=f"{market.snapshot:%Y%m%d}", design=design)
        at.update(e=int(e[h]), T=T[h], T0=T[i], T1=T[j])
        new = price_expiry(prep, e[h], lo, hi, tau[[i, j]], tau[h])
        rows += [at | x for x in new]
  return rows


def _worker(args):
  load, key = args
  return money(load(key), key)


def run(load, keys, out, workers=6):
  """Price the products on the snapshots `keys` into the new file `out`."""
  if out.exists():
    raise FileExistsError(out)
  tables = []
  with ProcessPoolExecutor(workers) as pool:
    jobs = pool.map(_worker, [(load, key) for key in keys])
    for key, rows in zip(keys, jobs):
      if rows:
        tables.append(pd.DataFrame(rows))
      print(f"{key}: {len(rows)} prices", flush=True)
  pd.concat(tables, ignore_index=True).to_parquet(out, index=False)


def summary(x):
  """By design and product, beyond two weeks, means over days of the means
  over hidden expiries: `half` the spread; the prices of the usual rule and of
  averages along rays with the power level, the mean of their difference
  (`change`) and of its size; the size of the difference between rays and
  equal strike at that same level (`shape`); and the distance of each rule to
  the market, where it has a price."""
  x = x[x["T"] > 14 / 365]
  key = ["design", "product", "z", "day", "e"]
  market = x[x.rule == "market"].set_index(key)
  near = market.half.xs("volatility", level="product").droplevel("z")
  x = x[x.rule != "market"]
  y = x.assign(name=x.rule + " " + x.level).pivot(
    index=key, columns="name", values="value"
  )
  half = market.half.reindex(y.index).to_numpy()
  other = near.reindex(y.index.droplevel(["product", "z"])).to_numpy()
  usual, rays = y["strike linear"], y["rays power"]
  parts = {
    "half": np.where(np.isnan(half), other, half),
    "usual": usual,
    "rays": rays,
    "change": rays - usual,
    "size": (rays - usual).abs(),
    "shape": (rays - y["strike power"]).abs(),
  }
  quoted = market.value.reindex(y.index)
  parts |= {f"error {c}": (y[c] - quoted).abs() for c in y}
  days = pd.DataFrame(parts, y.index).groupby(key[:4]).mean()
  return days.groupby(key[:3]).mean()
