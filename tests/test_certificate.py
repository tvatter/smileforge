"""Audit tests: outcome classes, short end, float vs rational, round trips, priors."""
import unittest
from fractions import Fraction as F

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from experiments.replay import DATA, bars, to_iv
from experiments.demo import synthetic
from volfit import (G8, Inconclusive, Rejected, Surface, Violation, certify, controls,
                    fit)
from volfit.exact import _scan, _tail, templates
from volfit.surface import basis


def replay(panel="b"):
    return np.loadtxt(DATA/f"replay_controls_{panel}.csv", delimiter=",")


def black(k, w):
    """Normalized Black call C/(D F) at log-forward strike k, total variance w."""
    v = np.sqrt(w)
    d1 = -k/v+v/2
    return ndtr(d1)-np.exp(k)*ndtr(d1-v)


def density(grid, row, k):
    """Gatheral-Jacquier g(k) of one slice, from the float spline."""
    a, *b = row
    f, d, dd = basis(grid).at(np.asarray(k)/a, second=True)
    f, d, dd = 1+f@b, d@b, dd@b
    z = k/a
    return ((2*f-z*d)**2/4 - (f+a*a*f*f/4)*d*d/4 + f*f*dd/2)/f**2


class Outcomes(unittest.TestCase):
    def test_scan_three_outcomes(self):
        self.assertEqual(_scan([2, -1, 2])[0], True)
        status, t = _scan([1, -3, 1])          # negative at t = 1/2
        self.assertIs(status, False)
        self.assertEqual(t, F(1, 2))
        # 9 (t - 1/3)^2 is nonnegative with a double root off the dyadic grid:
        # no finite subdivision proves it, and no witness exists.
        status, t = _scan([1, -2, 4])
        self.assertIsNone(status)
        self.assertLess(abs(t-F(1, 3)), F(1, 2**9))
        self.assertIs(_scan([0, 2, 1], strict=True)[0], False)

    def test_fixture_failures_are_proven(self):
        with self.assertRaises(Violation) as ctx:
            certify(G8, replay("a"))
        self.assertEqual(ctx.exception.check, "tail order")
        with self.assertRaises(Violation) as ctx:
            certify(G8, replay("d"))
        self.assertEqual(ctx.exception.check, "butterfly")
        k = ctx.exception.k
        row = replay("d")[ctx.exception.slice]
        self.assertLess(density(G8, row, np.array([k]))[0], 0)

    def test_invalid_input_is_neither(self):
        with self.assertRaises(Rejected) as ctx:
            certify(G8, [[-.1]+[0]*7])
        self.assertNotIsInstance(ctx.exception, (Violation, Inconclusive))

    def test_lee_boundary(self):
        # Scaled tail test with h = g = den = ad = 1 and level a: a*m = 2 is rejected.
        self.assertFalse(_tail(1, 1, 1, 1, 1, 1, 2, 1))
        self.assertTrue(_tail(4, 1, 1, 1, 1, 1, 1, 1))
        # A steep call wing fails as an exact violation, never as inconclusive.
        row = [.2]+[0]*6+[12.]
        with self.assertRaises(Violation):
            certify(G8, [row])

    def test_surface_refuses_both(self):
        for rows in (replay("a"), replay("d")):
            with self.assertRaises(Rejected):
                Surface(range(1, len(rows)+1), rows)


class ShortEnd(unittest.TestCase):
    def test_linear_scaling_keeps_density(self):
        # g for lambda*w is A - lambda*B' - lambda^2*C with C >= 0: concave in lambda,
        # so g >= 0 at lambda = 0 and 1 implies it on [0, 1].
        k = np.linspace(-1.5, 1.5, 3001)
        _, q, _ = synthetic("event")
        for rows in (replay("b"), fit(to_iv(bars()), term_sd=.15).surface.parameters,
                     fit(q).surface.parameters):
            certify(G8, rows)
            for lam in (1e-4, .01, .3, .7, 1.):
                a, *b = rows[0]
                f, d, dd = basis(G8).at(k/a, second=True)
                w, w1, w2 = lam*a*a*(1+f@b), lam*a*(d@b), lam*(dd@b)
                g = (1-k*w1/(2*w))**2 - w1**2/4*(1/w+1/4) + w2/2
                self.assertGreaterEqual(g.min(), -1e-12)

    def test_short_end_prices(self):
        s = Surface(range(1, 12), replay("b"))
        x = np.linspace(.6, 1.6, 2001)
        prev = np.maximum(1-x, 0)
        for t in np.linspace(.01, 1., 25):
            c = s.call(t, np.log(x))
            self.assertGreaterEqual(np.min(c-prev), -1e-14)
            self.assertGreaterEqual(np.min(np.diff(c, 2)), -1e-13)
            prev = c


class Numerics(unittest.TestCase):
    def test_float_matches_rational_spline(self):
        rng = np.random.default_rng(3)
        g, ticks, div, rows = templates(G8)
        knots = [F(t, g) for t in ticks]
        for _ in range(20):
            beta = rng.normal(size=len(G8)-1)
            for z in rng.uniform(-5, 4, 25):
                zf = F(float(z))
                j = min(max(next((i for i, kn in enumerate(knots) if kn > zf), len(knots))-1, 0),
                        len(knots)-2)
                h = knots[j+1]-knots[j]
                coef = [sum(F(r[i])*F(float(b)) for i, b in enumerate(beta))/div
                        for r in rows[4*j:4*j+4]]
                if zf < knots[0] or zf > knots[-1]:
                    edge = 0 if zf < knots[0] else 1
                    val = sum(coef) if edge else coef[0]
                    der = (coef[1]+2*coef[2]+3*coef[3] if edge else coef[1])/h
                    exact = val+der*(zf-knots[-1 if edge else 0])
                else:
                    t = (zf-knots[j])/h
                    exact = ((coef[3]*t+coef[2])*t+coef[1])*t+coef[0]
                approx = basis(G8).at(np.array([z]))[0][0]@beta
                self.assertLess(abs(approx-float(exact)), 1e-13*(1+abs(float(exact))))

    def test_iv_price_round_trip(self):
        s = fit(to_iv(bars()), term_sd=.15).surface
        for t in (.5, 1., 2.5, 7.3, 11.):
            k = np.linspace(-.25, .25, 41)
            iv = s.iv(t, k)
            c = s.call(t, k)
            np.testing.assert_allclose(black(k, t*iv**2), c, rtol=1e-12, atol=1e-15)
            # Independent inversion of the out-of-the-money price, which keeps
            # the information that an in-the-money call loses to rounding.
            np.testing.assert_allclose(s.otm(t, k)+np.maximum(-np.expm1(k), 0), c, rtol=1e-15)
            for kk, otm, vv in zip(k[::4], s.otm(t, k[::4]), iv[::4]):
                def price(w, kk=kk):
                    v = np.sqrt(w)
                    d1 = -kk/v+v/2
                    if kk >= 0:
                        return ndtr(d1)-np.exp(kk)*ndtr(d1-v)
                    return np.exp(kk)*ndtr(v-d1)-ndtr(-d1)
                with np.errstate(divide="ignore"):
                    w = brentq(lambda w: np.log(price(w))-np.log(otm), 1e-8, 4.,
                               xtol=1e-18, rtol=1e-15)
                self.assertAlmostEqual(np.sqrt(w/t)/vv, 1., delta=1e-12)

    def test_times_next_to_an_expiry(self):
        # One ulp beyond an expiry the weight rounds to 0 or 1: price that slice.
        s = fit(to_iv(bars()), term_sd=.15).surface
        k = np.linspace(-.25, .25, 11)
        for T in s.times[1:-1]:
            for t in (np.nextafter(T, 0), np.nextafter(T, 2*T)):
                np.testing.assert_allclose(s.iv(t, k), s.iv(T, k), rtol=1e-9)

    def test_far_wings_stay_in_bounds(self):
        # Log-space time values keep far wings finite, positive and below bounds.
        s = Surface((.01,), [[.01]+[0.]*7])
        for k in (-5., -1., 1., 5.):
            c = s.call(.01, k)
            self.assertTrue(np.isfinite(c))
            self.assertGreaterEqual(c, max(-np.expm1(k), 0.))
            self.assertLessEqual(c, 1.)


class Priors(unittest.TestCase):
    def test_start_and_prior_separate(self):
        _, q, _ = synthetic("smooth")
        r = fit(q, term_sd=.15)
        both = fit(q, previous=r.surface, term_sd=.15).surface
        split = fit(q, start=r.surface, prior_center=r.surface, term_sd=.15).surface
        self.assertEqual(both.parameters, split.parameters)
        cold = fit(q, term_sd=.15).surface
        init = fit(q, start=r.surface, term_sd=.15).surface
        self.assertNotEqual(init.parameters, both.parameters)
        self.assertTrue(certify(G8, init.parameters))
        self.assertEqual(cold.parameters, r.surface.parameters)
        with self.assertRaises(ValueError):
            fit(q, previous=r.surface, start=r.surface)

    def test_unsmoothed_event_keeps_calendar(self):
        _, q, _ = synthetic("event")
        n = len(np.unique(q[:, 0]))
        ts = np.full((n-1, len(G8)-1), .15)
        ts[n//2] = np.inf
        s = fit(q, term_sd=ts).surface
        self.assertTrue(certify(G8, s.parameters))
        a = fit(q, term_sd=np.inf).surface
        b = fit(q).surface
        np.testing.assert_allclose(np.array(a.parameters), np.array(b.parameters), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
