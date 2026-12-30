"""The condition for averages of V^2 along rays, in strikes (eq:level).

With w = V^2, h = 1 - k V'/V and D = -k (V^2)' the script proves that the
condition of thm:rays for the power 2 says D <= 96 h / (h + 3), and what the
text says on it: where a smile falls away from the money, the right side is
between 24 and 96, and the condition of averages of V implies this one. It also
proves the link between the two conditions of the introduction (eq:both).
"""

from tools import prove, var

w, h, k, V, V1 = var("w h k V V1")
D = 2 * w * (h - 1)
top = 96 * h / (h + 3)

prove("D is -k (V^2)'", D.subs({w: V**2, h: 1 - k * V1 / V}), -k * 2 * V * V1)
prove(
  "D <= 96 h / (h + 3) is the condition of the theorem for the power 2",
  4 * 3 * 4 - w * (h + 2 - 3 / h),
  (h + 3) / (2 * h) * (top - D),
)
prove("for h > 1 the right side is above 24", top - 24, 72 * (h - 1) / (h + 3))
prove("and below 96", 96 - top, 288 / (h + 3))
prove(
  "it follows from V^2 h <= 24",
  (h + 3) * (top - D),
  2 * (h - 1) * (h + 3) / h * (24 - w * h) + 48 / h * ((h - 1) ** 2 + 2),
)
prove("-k (V^2)' = 2 (V^2 - k V V') - 2 V^2", D, 2 * w * h - 2 * w)
