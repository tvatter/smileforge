"""The arms: fits (a Spec, or a fit of other.py) and, per fit, the repairs
run on it. PLAN.md says why each is here."""

from itertools import product

import numpy as np

from .engine import Spec

INF, OFF = float("inf"), 1e3  # OFF: a prior too weak to matter

LSCW = Spec()
# Repairs: name -> (metric, levels held, damped, steps). "own" is each fit's
# own: the Hessian of its objective, coupling included, levels held if data.
OWN = {"own": ("hessian", None, True, 10)}
SHORT = OWN | {"undamped": ("hessian", None, False, 10)}
REPAIRS = SHORT | {
  "block": ("block", None, True, 10),
  "center": ("center", None, True, 10),
}
VARIANTS = REPAIRS | {
  "sd": ("sd", None, True, 10),
  "atm-held": ("hessian", True, True, 10),
  "released": ("released", True, True, 10),
}
LONG = {"long": ("hessian", None, True, 60)}
# Fits whose repair is also given 60 steps ("long").
SLOW = (
  "bare",
  "F00000",
  "F10000",
  "F11000",
  "level-raw",
  "pspline-raw",
  "pspline-z-asinh",
  "tensor",
)


def removals():
  """LSCW less one ingredient, then less several."""
  L = LSCW
  out = [
    L,
    L.but("lscw-default", steps=6, min_quotes=1),
    L.but("-term", term=INF),
    L.but("-rough", rough=INF),
    L.but("-shape", prior_shape=OFF),
    L.but("-level-prior", prior_level=OFF),
    L.but("-huber", huber=1e9),
    L.but("-weights", weights="flat"),
    L.but("-term-rough", term=INF, rough=INF),
    L.but("-term-shape", term=INF, prior_shape=OFF),
    L.but("-rough-shape", rough=OFF, prior_shape=OFF),
    L.but("bare", term=INF, rough=OFF, prior_shape=OFF, damp_shape=1e9),
    L.but("bare-6steps", term=INF, rough=OFF, prior_shape=OFF, steps=6),
  ]
  out.append(
    L.but(
      "bare-ls",
      term=INF,
      rough=OFF,
      prior_shape=OFF,
      prior_level=OFF,
      huber=1e9,
      level="sigma",
    )
  )
  # Knots.
  for q in ("double:0.25", "double:1", "dense:0.5", "even:16", "asinh:16"):
    out.append(L.but(f"knots-{q}", knots=q))
    out.append(L.but(f"knots-{q}-term", knots=q, term=INF))
  # Normalization.
  for level in ("sigma", "rootT", "raw"):
    out.append(L.but(f"level-{level}", level=level))
    out.append(L.but(f"level-{level}-term", level=level, term=INF))
  out.append(L.but("level-raw-common", level="raw", rough_units="common"))
  # Ends free (C1) and the B-spline basis, at levels that are data.
  out.append(L.but("clamped", level="sigma", family="clamped"))
  # The coordinates in which the priors are independent.
  out.append(L.but("prior-values", prior_basis="values"))
  out.append(L.but("term-values", term_basis="values"))
  # Scales.
  out += [L.but(f"rough={v:g}", rough=v) for v in (0.1, 0.3, 1, 10, 30, 100)]
  out += [L.but(f"term={v:g}", term=v) for v in (0.05, 0.1, 0.2, 0.7, 1.5)]
  out += [L.but(f"shape={v:g}", prior_shape=v) for v in (0.3, 1, 10, 30)]
  return out


FACTORS = dict(
  z=(dict(level="raw"), dict(level="sigma")),
  knots=(dict(knots="even:16"), dict(knots="double:0.5")),
  rough=(dict(rough="gcv"), dict(rough=3.0)),
  term=(dict(term=INF), dict(term=0.35)),
  huber=(dict(huber=1e9), dict(huber=3.0)),
)


def factorial():
  """A natural spline per expiry by penalized least squares, smoothing by
  GCV, 16 even knots in k, and every combination of five ingredients added
  to it. Name: the digits of FACTORS, 1 for LSCW's side."""
  base = LSCW.but("plain", prior_shape=OFF, prior_level=OFF)
  out = []
  for bits in product((0, 1), repeat=len(FACTORS)):
    kw = {}
    for b, alt in zip(bits, FACTORS.values()):
      kw |= alt[b]
    out.append(base.but("F" + "".join(map(str, bits)), **kw))
  return out


def psplines():
  """Eilers and Marx's P-spline, as the earlier trial fitted it."""
  base = LSCW.but(
    "pspline-raw",
    family="clamped",
    penalty="diff",
    rough="gcv",
    knots="even:16",
    level="raw",
    term=INF,
    huber=1e9,
    prior_shape=OFF,
    prior_level=OFF,
  )
  z = base.but("pspline-z", level="sigma")
  return [
    base,
    z,
    z.but("pspline-z-asinh", knots="asinh:16"),
    z.but("pspline-z-asinh-floor", knots="asinh:16", gcv_floor=-3.0),
    z.but("pspline-z-asinh+rough", knots="asinh:16", rough=3.0, penalty="f2"),
  ]


def added():
  """Added after the BTC and synthetic results of the first sweep: one of
  LSCW's weak priors at a time, alone, on the plain splines."""
  pool = {s.name: s for s in [*psplines(), *factorial()]}
  out = []
  for n in ("pspline-raw", "pspline-z-asinh", "F00000", "F10000", "F11000"):
    s = pool[n]
    out.append(s.but(f"{n}+shape", prior_shape=3.0))
    if not n.startswith("F"):
      out.append(s.but(f"{n}+term", term=0.35))
      out.append(s.but(f"{n}+shape+term", prior_shape=3.0, term=0.35))
  return out


OTHER = ("cvi", "cvi-free", "tensor")


def arms(which="all"):
  """[(fit, repairs)]; a fit is a Spec or a name of OTHER."""
  out = []
  if which in ("all", "removals"):
    # The sweeps of scales and knots get the fit's own repair only.
    out += [
      (
        s,
        VARIANTS
        if s.name == "lscw"
        else SHORT
        if "=" in s.name or s.name.startswith("knots")
        else REPAIRS,
      )
      for s in removals()
    ]
  if which in ("all", "plain", "factorial"):
    out += [(s, SHORT) for s in factorial()]
  if which in ("all", "plain", "psplines"):
    out += [(s, SHORT) for s in psplines()]
  if which in ("all", "plain", "added"):
    out += [(s, SHORT) for s in added()]
  if which == "clamped":  # those that the start of the B-splines affects
    out += [(s, SHORT) for s in [*psplines(), *added()[:6]]]
    out += [(s, SHORT) for s in removals() if s.name == "clamped"]
  if which in ("all", "plain", "other"):
    out += [(s, SHORT) for s in OTHER]
  if which == "main":  # on all 121 days of spx-dev
    pool = {name_of(s): s for s, _ in arms()}
    out += [(pool[n], SHORT) for n in MAIN]
  if which == "long":
    pool = {name_of(s): s for s, _ in arms()}
    out += [(pool[n], LONG) for n in SLOW]
  return out


MAIN = (
  "lscw-default",
  "-term",
  "-rough",
  "-shape",
  "-rough-shape",
  "-term-rough",
  "-term-shape",
  "bare",
  "cvi",
  "cvi-free",
)

# Scored on held-out quotes.
HELD_OUT = (
  "lscw-default",
  "lscw",
  "-term",
  "-rough",
  "-shape",
  "-term-rough",
  "-rough-shape",
  "bare",
  "-huber",
  "-weights",
  "knots-double:1",
  "knots-double:0.25",
  "knots-even:16",
  "knots-asinh:16",
  "level-sigma",
  "level-raw",
  "prior-values",
  "term-values",
  "rough=0.3",
  "rough=1",
  "rough=10",
  "term=0.1",
  "term=0.2",
  "term=0.7",
  "F00000",
  "F10000",
  "F11000",
  "F11100",
  "pspline-z-asinh",
  "cvi",
  "cvi-free",
  "tensor",
)


def name_of(s):
  return s if isinstance(s, str) else s.name


assert np.isinf(INF)
