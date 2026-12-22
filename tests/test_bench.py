"""Benchmark harness tests. Skipped without the benchmark environment (pandas)."""
import unittest

import numpy as np

try:
    import pandas as pd
    from experiments.benchmark import audit, black, controls, splits
    from experiments.benchmark.models import Fitted, Volfit
    from experiments.benchmark.prep import build_market, prepare
    from experiments.benchmark.synthetic import Truth, market, ssvi_w
except ImportError:                      # core environment: numpy and scipy only
    pd = None


def usd_market(D=.98, F=102., S=100., seed=0, n=6):
    """Calls and puts in currency with known discount and forward."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2025-03-03T15:00Z")
    rows = []
    for j, T in enumerate(np.geomspace(.05, 1., n)):
        Fj = F*np.exp(.01*T)
        for K in Fj*np.exp(np.linspace(-.3, .25, 23)):
            k = np.log(K/Fj)
            w = ssvi_w(T, k, sigma=(.22, .02), rho=-.7, eta=1.1)
            for typ, price in (("C", black.call(k, w)), ("P", black.put(k, w))):
                mid = D*Fj*price*(1+1e-3*rng.normal())
                half = max(.05, .01*mid)
                rows.append(dict(source="test", underlying="X", snapshot_utc=t0, quote_utc=t0,
                                 expiry_utc=t0+pd.Timedelta(days=365*T), settlement="PM",
                                 instrument=f"{j}{typ}{K:.3f}", option_type=typ, strike=K,
                                 bid=max(mid-half, .05), ask=mid+half, bid_size=np.nan,
                                 ask_size=np.nan, mark=np.nan, venue_iv=np.nan, premium_unit="USD",
                                 spot=S, future=np.nan, tick_small=.05, tick_large=.1, tick_switch=3.,
                                 volume=np.nan, open_interest=np.nan))
    return pd.DataFrame(rows)


@unittest.skipIf(pd is None, "benchmark environment not installed")
class Harness(unittest.TestCase):
    def test_black_round_trip(self):
        for w in (1e-4, .01, .3):
            k = np.linspace(-6, 6, 51)*np.sqrt(w)      # down to about 1e-10 of ATM value
            np.testing.assert_allclose(black.implied_w(k, black.otm(k, w)), w, rtol=1e-9)
        k = np.linspace(-1.5, 1., 51)
        np.testing.assert_allclose(black.call(k, .04)-black.put(k, .04), -np.expm1(k), atol=1e-15)

    def test_parity_recovers_forward_and_discount(self):
        mk = build_market(usd_market())
        p = prepare(mk, np.ones(len(mk.groups), bool))
        Fj = 102.*np.exp(.01*p.T)
        np.testing.assert_allclose(p.D, .98, atol=2e-3)
        np.testing.assert_allclose(p.F, Fj, rtol=1e-3)

    def test_no_holdout_leakage(self):
        for df in (usd_market(), market("event", "base", seed=3)[0]):
            mk = build_market(df)
            for name, fold, test in splits.all_splits(mk.groups, mk.expiries):
                a = prepare(mk, ~test)
                bad = build_market(df)
                g = bad.groups
                g.loc[test, ["bid", "ask", "cbid", "cask", "pbid", "pask"]] *= 3.
                b = prepare(bad, ~test)
                for x, y in ((a.F, b.F), (a.D, b.D), (a.sigma_star, b.sigma_star)):
                    np.testing.assert_array_equal(x, y)
                tr = ~test
                pd.testing.assert_frame_equal(a.t[tr], b.t[tr])
                fa, fb = Volfit().fit(a), Volfit().fit(b)
                self.assertEqual(fa.status["surface"].parameters, fb.status["surface"].parameters)

    def test_split_designs(self):
        mk = build_market(market("smooth", "base", seed=0)[0])
        g = mk.groups
        blocks = splits.strike_blocks(g)
        self.assertTrue(np.all(sum(m.astype(int) for _, _, m in blocks) == 1))
        for _, g_e in g.groupby("e"):
            fold = np.zeros(len(g), int)
            for _, f, m in blocks:
                fold[m] = f
            f_e = fold[g_e.sort_values("strike").index]
            self.assertTrue(np.all(np.diff(f_e)[np.diff(f_e) != 0] != 0))
        held = splits.interior_expiries(g, mk.expiries)
        es = np.unique(g.e)
        for _, _, m in held:
            self.assertFalse(np.isin([es[0], es[-1]], np.unique(g.e[m])).any())
        put, call = [m for _, _, m in splits.wings(g)]
        self.assertTrue((g.side[put] == "P").all() and (g.side[call] == "C").all())

    def test_audit_flags_known_arbitrage(self):
        truth = Truth("smooth")
        p = np.array([.1, .2, .4])
        good = Fitted("ok", True, p, lambda j, k: truth.iv(p[j], k))
        self.assertFalse(audit.audit(good, np.full(3, .5))["any"])
        # Calendar: the middle pillar carries less total variance than the first.
        bad = Fitted("cal", True, p, lambda j, k: truth.iv(p[j], k)*(.6 if j == 1 else 1.))
        self.assertGreater(audit.audit(bad, np.full(3, .5))["calendar"]["count"], 0)
        # Butterfly: a narrow dip in IV makes calls locally concave in strike.
        dip = lambda j, k: truth.iv(p[j], k)*(1-.5*np.exp(-(np.asarray(k)/.01)**2))
        r = audit.audit(Fitted("bf", True, p, dip), np.full(3, .5))
        self.assertGreater(r["convexity"]["count"], 0)

    def test_controls_reproduce_reference(self):
        res = controls.run([Volfit("volfit-G8")])
        np.testing.assert_allclose(res["event"]["truth"], [.40080064, .44582122, .38303962], atol=5e-9)
        np.testing.assert_allclose(res["event"]["volfit-G8"]["errors_bp"], [19.29, -3.80, 37.46], atol=.01)
        self.assertAlmostEqual(res["event"]["convex_bound_bp"], 269.03, places=2)
        self.assertAlmostEqual(res["smooth"]["volfit-G8"]["max_bp"], 1.92, places=2)

    def test_sloped_forwards_keep_normalized_smiles(self):
        a = build_market(market("smooth", seed=1, mu=0.)[0])
        b = build_market(market("smooth", seed=1, mu=1.)[0])
        pa = prepare(a, np.ones(len(a.groups), bool))
        pb = prepare(b, np.ones(len(b.groups), bool))
        np.testing.assert_allclose(pa.t.k, pb.t.k, atol=1e-12)
        np.testing.assert_allclose(pa.t.mid_iv, pb.t.mid_iv, rtol=1e-9)
        sa, sb = Volfit().fit(pa).status["surface"], Volfit().fit(pb).status["surface"]
        np.testing.assert_allclose(sa.parameters, sb.parameters, rtol=1e-7)

    def test_refinement_is_certified_and_reduces_blend_bias(self):
        df, tr = market("smooth", seed=2)
        mk = build_market(df, truth=tr)
        g = mk.groups
        prep = prepare(mk, np.ones(len(g), bool))
        plain, fine = Volfit().fit(prep), Volfit(refine=4).fit(prep)
        s = plain.status["surface"]
        self.assertEqual(fine.status["refine_rejected"], 0)
        k = np.linspace(-.4, .4, 41)
        for j in range(len(s.times)):                  # pillars unchanged
            np.testing.assert_array_equal(plain.iv(s.times[j], k), fine.iv(s.times[j], k))
        t = .5*(s.times[3]+s.times[4])
        truth = tr.iv(t, k)
        err = lambda f: np.sqrt(np.mean((f.iv(t, k)-truth)**2))
        self.assertLess(err(fine), .5*err(plain))


if __name__ == "__main__":
    unittest.main()
