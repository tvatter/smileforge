"""The condition for averages of V^2 along rays, in strikes (eq:level).

For the power 2 the condition of thm:rays is a quadratic inequality in
D = -k (V^2)'. The script proves that it says D <= A(w) with w = V^2 and
A(w) = 48 - 4 w + 4 (w^2 - 12 w + 144)^(1/2), and what the text says on A: it
decreases from 96 to 24, and the condition of averages of V implies this one.
"""

from tools import prove, var

w, h, r = var("w h r")  # r is the square root in A
D = 2 * w * (h - 1)


def bound(D):
  """Positive for D between its two roots."""
  return 192 * w - 8 * (w - 12) * D - D**2


prove(
  "D <= A(w) is the condition of the theorem for the power 2",
  bound(D),
  16 * w * h * (36 + w * (3 - h) ** 2 / (4 * h) - w * h) / 3,
)
prove("at the least value of D, which is -2 w", bound(-2 * w), 12 * w**2)
square = w**2 - 12 * w + 144
prove("the root A(w)", bound(48 - 4 * w + 4 * r), 16 * (square - r**2))
prove("the other root", bound(48 - 4 * w - 4 * r), 16 * (square - r**2))
prove("r > w - 6, so A decreases", square - (w - 6) ** 2, 108)
prove("A(0) = 96, where r = 12", (48 - 4 * w + 4 * r).subs({w: 0, r: 12}), 96)
prove(
  "A(w) - 24 = 432 / (r + w - 6), which tends to 0",
  (24 - 4 * w + 4 * r) * (r + w - 6),
  432 + 4 * (r**2 - square),
)
prove(
  "4 r > 2 w, so A(w) > 48 - 2 w",
  16 * square - 4 * w**2,
  12 * (w - 8) ** 2 + 1536,
)
prove("V^2 - k V V' <= 24 is D <= 48 - 2 w", 48 - 2 * w - D, 2 * (24 - w * h))
