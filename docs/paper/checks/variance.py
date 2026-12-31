"""The weaker condition for averages of V^r along rays with r >= 2 (eq:weaker).

With w = V^2 and h = 1 - k V'/V it bounds w (h + (r - 1) (2 - 3 / h)) by
4 (r + 1) (r + 2). The script proves what the text says on it. It follows from
w h <= 12 (r + 1), and it always holds for h <= 1, that is, at the money and
where the smile rises away from it. For the power 2 it says that D = -k (V^2)'
is at most 96 h / (h + 3), and where the smile falls this is between 24 and 96
(eq:variance). The largest D that it allows depends on the volatility. It falls
from 96 to 24 as V grows, so 24 is sharp only in the limit of high volatilities
(prop:beyond). constant.py has whole smiles near this limit, at V = 35.
"""

import sympy as sp
from tools import prove, var

w, h, r, k, V, V1 = var("w h r k V V1")
left = w * (h + (r - 1) * (2 - 3 / h))
right = 4 * (r + 1) * (r + 2)
D = 2 * w * (h - 1)
top = 96 * h / (h + 3)

prove(
  "it follows from V^2 h <= 12 (r + 1)",
  3 * (right - left),
  (r + 2) * (12 * (r + 1) - w * h) + (r - 1) * w * (3 - h) ** 2 / h,
)
# h = 1 / (1 + s) and r = 2 + t, with s and t not negative.
s, t = var("s t")
low = sp.expand(((1 + t) * (1 + 3 * s) * (1 + s)) - 1)
prove(
  "with h = 1 / (1 + s) and r = 2 + t the left side is",
  left.subs({h: 1 / (1 + s), r: 2 + t}),
  -w * low / (1 + s),
)
if any(c < 0 for c in sp.Poly(low, s, t).coeffs()):
  raise SystemExit("FAILED: the left side for h <= 1")
print("proved: it is not positive for h <= 1 and r >= 2")
prove("D is -k (V^2)'", D.subs({w: V**2, h: 1 - k * V1 / V}), -k * 2 * V * V1)
prove(
  "for r = 2 it says that D <= 96 h / (h + 3)",
  (right - left).subs(r, 2),
  (h + 3) / (2 * h) * (top - D),
)
prove("for h > 1 the right side is above 24", top - 24, 72 * (h - 1) / (h + 3))
prove("and below 96", 96 - top, 288 / (h + 3))

# The largest D at a given w: both D = 2 w (h - 1) and D = 96 h / (h + 3).
level = 48 * h / ((h + 3) * (h - 1))
prove("it is reached where w is", D.subs(w, level), top)
prove(
  "this w falls as h grows",
  level.diff(h),
  -48 * (h**2 + 3) / ((h + 3) * (h - 1)) ** 2,
)
prove("while the largest D grows", top.diff(h), 288 / (h + 3) ** 2)
if [level.limit(h, 1, "+"), level.limit(h, sp.oo)] != [sp.oo, 0]:
  raise SystemExit("FAILED: every volatility has its h > 1")
if [top.subs(h, 1), top.limit(h, sp.oo)] != [24, 96]:
  raise SystemExit("FAILED: the limits 24 and 96")
print("proved: the largest D falls from 96 to 24 as V grows from 0")
for size in ("0.2", "1", "3.4641", "10", "35", "100"):
  x = sp.Float(size) ** 2
  h1 = max(sp.Poly(x * (h + 3) * (h - 1) - 48 * h, h).nroots())
  print(f"  V = {size}: -k (V^2)' can be up to {float(top.subs(h, h1)):.2f}")
