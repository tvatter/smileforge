# Certified volatility-surface fitting: benchmark note

*Status: working note for a later paper. All numbers come from `python -m experiments.benchmark report`,
which writes the full tables and per-snapshot CSVs to `data/results/report/` (not tracked).
Data snapshots are listed with their SHA-256 in [`../data/manifest.csv`](../data/manifest.csv).*

## Decision in brief

- **The method now (December 2026).** `fit`'s defaults are the configuration chosen in §8a: the
  coverage grid built from the quotes (knots at 0 and ±0.5, then doubling), a prior on the
  roughness $\int f''^2$ of each smile (sd 3) over a weak prior on the shape parameters (sd 3),
  term smoothing that grows with the square root of the gap between expiries (0.5 per
  square-root year, about 0.15 over a month) and four inserted slices per gap. The benchmark labels it `smileforge`. The results below were measured with the draft
  method (fixed G8 grid, shape prior sd 0.5, no roughness prior), now the `legacy` models; they
  are to be replaced by the confirmation run. <!-- TODO(rerun) -->
- **Recommended configuration.** Use the eight-knot grid G8 with adjacent-expiry shape smoothing
  (0.15 per gap, whatever its length, as in the `legacy` models). When prices are needed between listed expiries, add the certified time
  refinement, `smileforge.refine(surface, 4)`, which inserts four certified slices per gap
  (`smileforge-G8-smooth-r4`); `fit` now does this by default (`slices=4`), and repairs
  inserted slices that fail before giving a gap up. <!-- TODO(rerun) --> On the
  crypto test dates this configuration:
  - is within 0.05 half-spreads of the best model on held-out quotes;
  - carries a continuous no-arbitrage certificate on every fit;
  - fits in 26–30 ms on one core.

  For equity index chains, extend the knot range into the far put wing (W10 below). On one day of
  SPX this lowered the error from 2.41 to 1.44 half-spreads and gave the best result of any model.
  The grid was chosen after seeing that day, so it must be confirmed on fresh dates.
- **Where the extra flexibility pays.**
  - Non-convex (event) smiles, which SVI and SSVI cannot represent at all.
  - Outliers and missing wings, where the robust loss and priors keep smileforge stable while CVI and
    the spline degrade.
  - Arbitrage. Smileforge has no failed fit and no audit flag on any of its 431 audited surfaces per
    configuration (60 synthetic, 368 crypto, 3 SPX). CVI is flagged on all 368 crypto test
    surfaces, and the spline on every audited surface in every dataset.
  - Latency: about 50–100× faster than CVI, and faster still than SVI.
- **Where simpler models win.**
  - SSVI wins on surfaces from its own family: 26 bp truth RMSE against 58–120 bp for smileforge
    on smooth synthetic markets. There it is correctly specified: the smooth and skew truths are
    power-law SSVI, the family fast-vollib fits, so this is a well-specified benchmark rather
    than a surprise.
  - The unconstrained tensor spline is marginally best on crypto test quotes overall
    (−0.05 half-spreads, 95% CI [−0.09, −0.01]), but it violates static arbitrage on every fit
    and prices only 93% of the targets.
  - CVI is best on crypto held-out strike blocks and wings, by 0.1–0.2 half-spreads.
- **What the certificate costs.**
  - Time: 2.5–4.6 ms per fit, 32–41% of fit time on crypto and synthetic data, 20% on SPX.
  - Accuracy: none directly. The accuracy price of the guarantee came from the conservative time
    interpolation. Between distant expiries it raised wing IVs by 100–500 bp. Certified refinement
    removes most of that bias, at 2–3× the fit time.

## 1. What was compared

| Model | Implementation | Guarantee | Time interpolation |
|---|---|---|---|
| smileforge-G5/G7/G8 (± `-smooth`) | this repository | **continuous certificate**: exact rational check of every slice (positivity, density on each cubic cell, both affine wings) and of adjacent pairs (merged-partition gaps, tail-slope order) | normalized calls at fixed K/F, exact ATM-variance weight (after Gatheral–Jacquier Lemma 5.1) |
| smileforge-`-r4` | as above + `smileforge.refine` with 4 slices per gap | same certificate, also covering the inserted slices | as above, between refined slices |
| smileforge | `fit` defaults: coverage grid, roughness prior, term smoothing, 4 inserted slices | as above | as above |
| CVI | vol-surface-cvi @401a12b, cvxpy 1.8.2, Clarabel 0.11.1 | **finite grid**: linearized butterfly on 50 points per slice (iterated), calendar on 20 points at fixed strike, positivity on the first expiry | none native; benchmark blend (as smileforge), labeled |
| SVI | fast-vollib @ea4f7dd, raw SVI per slice | **none** (optional soft butterfly penalty) | native, linear in w at fixed k |
| SSVI | fast-vollib, power-law φ | **analytic sufficient condition** as implemented (θ monotone; φ bounds) | native |
| Spline | fast-vollib tensor P-spline in w(k, T) | **none** | native |

Our adapters keep native objectives, constraints and diagnostics; see
[`models.py`](../src/experiments/benchmark/models.py). The smileforge certificate concerns the mathematical spline.
Floating-point evaluation and IV inversion were tested separately, in three ways:
- float against rational spline values;
- IV↔price round trips;
- the common audit, where smileforge's worst convexity residual is 5×10⁻¹³, i.e. rounding.

## 2. Data and protocol

- **Synthetic** (60 markets): three truths × four modes × five seeds, 12 expiries, 36 strikes each,
  with bid and ask set around a known, arbitrage-free truth.
  - Truths: SSVI smooth, SSVI steep skew (both power-law SSVI, so the SSVI comparator is correctly
    specified on them), and an event, i.e. a lognormal with a ±10% jump at 20 days, whose total
    variance is non-convex in k.
  - Modes: base, sparse wings, outliers, a missing call wing.
  - Scoring uses the noiseless truth.
- **Crypto**: Deribit BTC and ETH options at 12:00 UTC each day of 2025, exported from frozen
  5-minute quote caches.
  - Quotes stale by an hour or more are blanked.
  - Forwards come from the matched future where one exists (about 70% of rows), otherwise from a
    training-only parity fit.
  - Development dates: January–June, every 14th day (26 snapshots).
  - Test dates: every day from July to December (368 snapshots).
  - Six live snapshots from the public API (21 Dec 2026) give a current-regime check.
- **SPX**: three yfinance snapshots of ^SPX on 21 Dec 2026, about 59 listed expiries each.
  - Forwards and discount factors come from a robust put–call parity fit on training strikes only.
  - Yahoo quotes are delayed and not synchronized across strikes.
  - There is no date split, so SPX results are a single-day check.
- **Held-out designs**, grouping calls and puts at the same (K, T):
  - contiguous strike blocks (five folds of four strikes);
  - whole wings (outer 25% of each side);
  - whole interior expiries, dealt round robin into five folds, so each fold holds out about a
    fifth of them, almost always one at a time; the first and last expiries are never held out.

  A test verifies that corrupting held-out quotes leaves preparation and fit bit-identical.
  The expiry results below (the "expiries" columns, expiry holdouts in §7) were measured under the
  previous design, every other interior expiry in two folds; they are to be rerun under this one.
- **Metrics.** The main metric is distance outside the bid–ask spread,
  max(B − P̂, 0, P̂ − A) / max((A − B)/2, ε), with ε equal to half a tick in premium units:
  - SPX: 0.05/0.10 USD ticks;
  - Deribit: 0.0001/0.0005 coin ticks.

  Also reported: share inside the spread, IV error in bp, coverage, reliability counts, and
  common-support figures (targets every model prices).
- **Tuning.** Each family had an equal budget of four configurations, selected on the crypto
  development dates and frozen in [`frozen.json`](../src/experiments/benchmark/configs/frozen.json)
  before scoring the test dates. The tuned choices changed test results by ≤ 0.03 half-spreads,
  so defaults are reported.

## 3. Reproducibility checks

- The untouched reference reproduced its unit tests and every non-timing number of the regression
  benchmark, to ≤ 10⁻¹⁴ relative.
- Renaming and the certificate changes left those outputs bit-identical.
- Section-3 controls (T = 30/365, 22 training strikes, 3 held out, IV error scale 0.001, G8 with
  default priors):

| Control | smileforge-G8 | CVI | SVI / SSVI | Spline |
|---|---|---|---|---|
| Event smile, errors at k = −0.1, 0, 0.1 (bp) | +19.29, −3.80, +37.46 (certified) | −0.76, +6.09, +2.55 | −611.8, −1092.3, −495.1 | +22.9, −33.6, +24.4 |
| Smooth SSVI, max abs error (bp) | 1.92 | 0.62 | 0.00 | 0.75 |

The event truth IVs at k = −0.1, 0, 0.1 are (0.40080064, 0.44582122, 0.38303962). No convex-in-k family
can get within **269.03 bp**; the fitted SVI and SSVI land on that bound or beyond it. CVI beats
smileforge on both controls.

## 4. Certificate audit

The certificate was checked against Gatheral–Jacquier §§2–5; details are in
[`certificate.md`](certificate.md). The audit settled these points:
- **Rejection outcomes.** A rejection is either a `Violation`, which carries an exact witness
  (check, slice, k), or `Inconclusive` (subdivision depth exhausted). Neither builds a `Surface`.
- **Fixtures.** Of the replay fixtures, one certifies, one fails tail order (a proven violation),
  and two fail the density test with a negative density at k ≈ −0.18.
- **Short end.** Scaling the first slice linearly in t preserves g ≥ 0, because g is concave in
  the scale.
- **Time interpolation.** Between expiries, normalized calls are blended as in
  Gatheral–Jacquier Lemma 5.1, with a weight that makes ATM total variance exactly linear in time.
  Linear-in-time weights would leave interpolated ATM vols about 90 bp low.
- **Saturated weight.** A time within rounding of an expiry prices that expiry's slice rather than
  raising.

**Floating point.** The rational certificate covers the spline, not its float evaluation. Across
all fits the common audit found no smileforge violation above 10⁻¹⁰ in normalized-call or slope units.

## 5. Calendar convention in the CVI implementation

The pinned `qp_builder` imposes calendar order at a fixed absolute strike. It shifts the next
coordinate by log(F_i/F_{i+1}) and then clips it to the knot range. The paper's eq. (1) states the
order at fixed K/F. We fitted identical normalized smiles (weekly expiries, event shape) with
forwards exp(μT), across 10 seeds, and scored at common k:

| Case | CVI RMSE (bp, median) | fixed-k crossings at pillars (median) | audit calendar flags at fixed x (median) | failures |
|---|---|---|---|---|
| flat F | 15.3 | 143 | 70 | 0/10 |
| sloped F, μ = 0.3 | 15.2 | 217 | 70 | 0/10 |
| sloped F, μ = 1.0 | 49.8 | 360 | 182 | 1/10 (cvxpy error) |
| fixed-k patch (labeled variant) | 15.3 | 143 | 70 | 0/10 |
| smileforge-G8 (any F) | 36.3 | 0 | 0 | 0/10 |

The magnitudes are small (worst crossing below 4×10⁻⁴ in total variance). Even with flat forwards,
crossings occur between the 20 constrained points. With steep forward slopes, however, the
implemented convention costs accuracy and adds crossings at fixed k. This observation concerns
the repository's code, not the paper.

## 6. Results

![held-out error against fit latency](figures/error_vs_latency.png)

*Latency is the single-core median from the timing run (interleaved, 15 repetitions); bars run to
p95. Error is the held-out mean over all splits: truth RMSE for synthetic data, distance outside
the spread for markets.*

**Crypto test dates** (368 snapshots, 232k held-out targets per model). Columns:
- coverage: share of targets the model prices;
- inside: share inside the spread over all targets, with unpriced targets counted as outside;
- mean distance: half-spreads, on common support;
- by split: mean distance per held-out design.

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| smileforge-G8 | 1.00 | 0.51 | 1.74 | 0.48 | 0.87 | 3.41 | 66.0 |
| smileforge-G8-smooth | 1.00 | 0.55 | 1.62 | 0.24 | 0.52 | 3.45 | 56.0 |
| **smileforge-G8-smooth-r4** | 1.00 | 0.70 | 0.39 | 0.24 | 0.52 | 0.59 | 32.0 |
| smileforge-G7-smooth | 1.00 | 0.59 | 1.60 | 0.17 | 0.40 | 3.49 | 47.1 |
| smileforge-G5 | 1.00 | 0.34 | 2.05 | 0.96 | 1.32 | 3.43 | 110.2 |
| CVI | 1.00 | 0.60 | 1.59 | 0.12 | 0.33 | 3.52 | 45.5 |
| SVI | 1.00 | 0.69 | 1.58 | 0.67 | 1.92 | 3.06 | 33.2 |
| SSVI | 1.00 | 0.36 | 1.16 | 1.02 | 1.34 | 1.25 | 90.1 |
| Spline | 0.93 | 0.69 | 0.35 | 0.12 | 0.45 | 0.60 | 29.6 |

Paired per-snapshot differences against smileforge-G8-smooth-r4, on common support, with 95% intervals
from a weekly block bootstrap (negative favors the other model):
- Spline: −0.05 [−0.09, −0.01] overall, −0.18 in the far wings, +0.12 for 90 days to 1 year.
- CVI: +1.22 [+1.16, +1.29] overall; −0.10 on strike blocks and −0.19 on wings.
- G7-smooth: −0.07 on strike blocks, −0.15 on wings.

The full stratified table is in `data/results/report/RESULTS.md` after running the report.

**SPX, 21 Dec 2026** (3 snapshots, 76k held-out targets per model; same columns):

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| smileforge-G8-smooth | 1.00 | 0.35 | 2.41 | 1.37 | 4.60 | 3.06 | 10.3 |
| smileforge-G8-smooth-r4 | 1.00 | 0.36 | 2.38 | 1.37 | 4.60 | 3.00 | 9.6 |
| smileforge-W10 (diagnostic) | 1.00 | 0.56 | 1.44 | 0.48 | 2.36 | 2.37 | 4.8 |
| smileforge-G5 | 1.00 | 0.08 | 6.39 | 5.33 | 11.31 | 6.41 | 29.2 |
| CVI | 1.00 | 0.49 | 2.92 | 1.92 | 5.07 | 3.62 | 5.7 |
| SVI | 1.00 | 0.17 | 4.98 | 2.81 | 15.72 | 6.35 | 18.7 |
| SSVI | 1.00 | 0.06 | 9.53 | 8.64 | 13.99 | 9.49 | 48.0 |
| Spline | 0.98 | 0.41 | 3.51 | 0.80 | 1.99 | 6.61 | 8.2 |

**Synthetic** (truth IV RMSE in bp, by held-out design):

| model | expiries | strike blocks | wings | inside |
|:--|--:|--:|--:|--:|
| smileforge-G8 | 352 | 71 | 118 | 0.69 |
| smileforge-G8-smooth | 348 | 56 | 110 | 0.71 |
| smileforge-G8-smooth-r4 | 221 | 56 | 110 | 0.87 |
| smileforge-G5 | 390 | 79 | 126 | 0.64 |
| CVI | 357 | 98 | 163 | 0.68 |
| SVI | 1823 | 253 | 218 | 0.77 |
| SSVI | 218 | 75 | 118 | 0.86 |
| Spline | 272 | 146 | 300 | 0.70 |

The interior-expiry RMSE is dominated by the event truth: no time interpolation can recover a jump
between two listed expiries. By mode, on strike blocks and wings:
- base mode: CVI is best (31 bp against 51 for smileforge-G8-smooth);
- missing call wing: CVI 25 bp against 50;
- outliers: CVI degrades to 211 bp, while smileforge-G8-smooth holds at 102 and SSVI at 95.

By truth family:
- SSVI is best on its own families (smooth: 26–30 bp), where it is correctly specified;
- smileforge is best on the event family (strike blocks 58 bp against 96 for CVI and 125 for SSVI).

**Reliability and guarantee scope** (all attempted fits; audit = fits flagged on slope, convexity
or calendar on the common grid, tolerance 10⁻¹⁰):

| | synthetic fits / failed / audit-flagged | crypto test | SPX | worst audit violation (crypto, slope units) |
|---|---|---|---|---|
| smileforge (all grids, incl. -r4) | 600 / 0 / 0 | 3680 / 0 / 0 | 30 / 0 / 0 | 5×10⁻¹³ (rounding) |
| CVI | 600 / 3 / 45 of 60 | 3680 / 0 / 368 of 368 | 30 / 0 / 3 of 3 | convexity 0.013 |
| SVI | 600 / 0 / 41 of 60 | 3680 / 0 / 362 of 368 | 30 / 0 / 3 of 3 | convexity 1.1, calendar 0.95 |
| SSVI | 600 / 0 / 0 | 3680 / 0 / 0 | 30 / 0 / 0 | rounding |
| Spline | 600 / 0 / 60 of 60 | 3680 / 0 / 368 of 368 | 30 / 0 / 3 of 3 | convexity 8.0 |

Further reliability notes:
- CVI hit its default 5-iteration cap without meeting its 10⁻⁶ convergence test in 98% of crypto
  fits; its solver status was always optimal.
- SVI reported solver flags on 274 of 600 synthetic fits.
- The spline leaves 2.5–7% of targets unpriced, outside its fitted domain; they count as failures
  in "inside".
- No failed fit was ever replaced by a previous surface.
- <!-- TODO(rerun): measured before inserted slices were repaired -->
  Certified refinement left some gaps on the plain blend. For the smoothed variant that was 1 gap
  in 3,680 crypto fits, 2 in 600 synthetic fits and 28 in 30 SPX fits; without smoothing, 2,284
  in crypto, where tied wing slopes are common. Each such gap is counted.

**Speed** (single performance core, NumPy 2.3.5, SciPy 1.17.0, median ms from observations to a
usable surface):

| model | crypto | synthetic | SPX |
|:--|--:|--:|--:|
| smileforge-G5 | 7.3 | 7.3 | 58 |
| smileforge-G8-smooth | 10.1 | 10.2 | 109 |
| smileforge-G8-smooth-r4 | 28.5 | 32.2 | 214 |
| smileforge-W10 | — | — | 133 |
| CVI | 512 | 528 | 11,711 |
| SVI | 1,368 | 361 | 41,452 |
| SSVI | 41 | 55 | 2,658 |
| Spline | 4.9 | 6.4 | 620 |

Other timing results:
- **Queries.** 10,000 strikes cost 1.8 ms at an expiry and 32 ms between expiries for smileforge,
  where each price is inverted from blended calls. That is about 0.5–6 ms for the native
  SSVI/SVI/spline models; CVI with the benchmark blend takes 38 ms.
- **External audit.** Timed separately, at 5–60 ms.
- **First call** in a fresh process: about 630 ms for imports and preparation, after which
  smileforge's first fit takes 8–13 ms.
- **Sequential updates and warm starts**, over 12 successive markets:

  | variant | ms per update | Newton steps | truth RMSE (bp) |
  |---|---|---|---|
  | cold start | 8.9 | 5 | 12.9 |
  | numerical start only | 8.8 | 4.2 | 12.9 |
  | prior center only | 9.0 | 5 | 13.2 |
  | both (`previous`) | 8.6 | 4 | 13.2 |

  Warm starts save at most one Newton step. Centring the prior on the previous surface is a
  statistical choice; it slightly hurt here on independent draws. No speed-up is claimed.

## 7. Why each approach wins where it does

- **Between expiries.** Blending normalized calls of two expiries with one weight for all strikes
  is arbitrage-free. But it mixes two terminal laws, and the mixture has fatter wings. Held-out
  interior expiries were therefore biased upward by 100–500 bp in the wings, for smileforge and for
  CVI under the same blend, even on smooth SSVI truth.
  - Certified refinement interpolates ATM total variance and shape in time and certifies the new
    slices. A minimal, center-weighted correction keeps wing slopes ordered; without it about half
    the gaps fail tail order.
  - With refinement, crypto expiry holdouts fall from 3.45 to 0.59 half-spreads, level with the
    spline at 0.60.
  - More slices per gap help steadily (`--models slices`, G8 with term smoothing, crypto test
    dates; fit plus refinement time on a cluster node, not the timing protocol):

    | slices | mean distance | expiry holdouts | ms |
    |--:|--:|--:|--:|
    | 1 | 0.54 | 0.91 | 21 |
    | 2 | 0.45 | 0.68 | 25 |
    | 4 | 0.41 | 0.59 | 34 |

    Two slices instead of four lose 0.10 half-spreads on expiry holdouts (95% CI [0.07, 0.13],
    weekly block bootstrap; the same on the development dates and with W10), for a fifth to a
    quarter of the time. Four stays the default. On SPX, with dense expiries, the slice count
    changes nothing.
  - On SPX, where expiries are dense, refinement barely matters. There the residual expiry error
    is shared by all models and includes the forward and discount interpolated for the missing
    expiry.
- **Missing wings and outliers.** smileforge's Huber loss, priors and term smoothing keep shapes
  stable. CVI's QP fits the quotes it is given closely: best in clean data, worst under outliers.
  The spline extrapolates freely: 300 bp in synthetic wings and arbitrage in every fit.
- **Parametric fit.** SSVI is unbeatable when the truth is SSVI, as a correctly specified model
  should be, and poor otherwise: 9.5
  half-spreads on SPX, and a 269 bp floor on the event smile.
- **Knot range.** G5 is too stiff everywhere. G7 against G8 depends on the market: G7 is better on
  crypto, G8 on SPX. SPX puts extend to z ≈ −26 ATM standard deviations, past G8's last knot at
  −3.5; a knot at −6 (W10) halves the SPX wing error.

## 8a. Choosing the grid and the prior

On the crypto development dates (26 snapshots) and the synthetic markets, 61 configurations
crossed knot grids with prior structures, all with term smoothing and four inserted slices:

- grids built from the quotes, with knots at 0 and ±h (h = 0.5 or 1), then doubling, or a ladder
  of rungs, out to an outer knot per side at the median or the maximum over expiries of each
  expiry's most extreme quoted z, rounded up to 2, 3, 4, 6, 8, 12, 16, 24 or 32;
- independent priors as before, or a roughness prior on each shape over a weak independent
  prior (sd 3): squared jumps of f'' between knots (the squared analog of CVI's penalty),
  $\int f''^2$, or squared differences of adjacent secant slopes, each at sd 0.3, 1 and 3.

Findings, in half-spreads on crypto-dev (strike blocks / wings / expiries, the expiry design then
holding out every other interior expiry):

- The range and the prior only work together. Outer knots at the maximum are needed for the
  wings (at the median, wings stay at 0.59–0.80 under any prior), but under the independent
  prior a wide grid still flattens them (0.61). A roughness prior at sd 1–3 brings them to about
  0.23–0.25 and removes the wing bias for |z| < 4. The far put wing beyond z = −4 stays low, as it
  does for CVI.
- The form of the roughness penalty barely matters: the three forms land within 0.01–0.02 of
  each other at sd 1–3. Jumps of f'' at sd 1 were best (0.10 / 0.23 / 0.55); $\int f''^2$ at sd 3,
  chosen because the natural spline is the curve that minimizes it between its knot values, gave
  0.11 / 0.25 / 0.55 at the same speed, and about 14 bp more truth error in synthetic wings.
- On crypto-dev, h = 1 matched h = 0.5 and was about 20% faster, so h = 1 was chosen first; SPX
  overturned it (below). Ladder spacing gives the same wings but many more refinement gaps on the
  plain blend, so doubling stays.
- Every configuration beat CVI's default on synthetic data, and on crypto-dev the chosen one beat
  CVI's best variant on every design (CVI: 0.20 / 0.38 / 4.5, unrefined).

The package keeps only the chosen form: `coverage_grid` with doubling spacing and the $\int f''^2$
prior. The other penalties and the ladder spacing were exploration code and are not kept. The
choice was made on development dates and is confirmed on the test dates and SPX.
<!-- TODO(rerun): confirmation results. -->

**SPX and the change to h = 0.5 with gap-scaled smoothing.** With h = 1 and a flat term scale of
0.15, the SPX confirmation (three snapshots, all 39 fits) rejected 6 fits: the fourth strike
block and the call-wing holdout on each snapshot. The cause was near the money, not in the
repair. Long-dated SPX quotes are tight (about 2 bp of IV) and curve within |z| < 1. With knots
only at 0 and ±1 the fit bent the inner cells by moving unquoted outer knots, down to f ≈ −10 at
z = 4–6. That left about 1,000 violated constraints, more than the repair can clear in its step
budget. Stronger roughness priors, penalties on the wing-slope sign and order, and outer knots at
the median did not fix it. Knots at ±0.5 do: the repair then converges in 2–6 steps. Scaling the
term smoothing with the square root of the gap stops near-duplicate expiries (hours or a day
apart) from drifting apart and loosens long gaps; at a one-month gap it equals the old 0.15.
Together, on the hub, before the confirmation rerun:

- SPX: 39 of 39 fits certified (was 33), median fit 0.5 s (was 2.6 s), 174 refinement gaps left
  on the plain blend (was 326).
- crypto-dev, against h = 1 with flat smoothing (weekly block bootstrap, half-spreads): strike
  blocks +0.018 [+0.003, +0.036], all from deep-put extrapolation in the outermost block; wings
  −0.009 [−0.033, +0.016]; expiries −0.004 [−0.012, +0.005]. Still ahead of CVI on all three.
- Synthetic, truth error: wings 65.0 → 55.8 bp, strike blocks and expiries unchanged.
<!-- TODO(rerun): replace with the confirmation rerun under the new defaults. -->

## 8. Recommendation and the cost of the certificate

- <!-- TODO(rerun): superseded by §8a's defaults --> Ship G8 with term smoothing as the default, and use `smileforge.refine` for between-expiry
  prices. Choose the outer knots from the market's moneyness range (W10 for index
  puts), and confirm that choice on new SPX dates before freezing it.
- The certificate takes 32–41% of a crypto or synthetic fit (2.5–4.6 ms) and 20% of a W10 SPX fit
  (27 ms), and certified refinement spends nearly all its time in it. A floating-point pre-screen
  would only speed up rejections, which the fit rarely produces. What pays is not proving a slice
  or pair twice: proofs are cached on the exact stored numbers, so the fitted slices inside a
  refined surface, and refinement's re-checks of a gap that fails, cost a lookup.
- It has not cost held-out accuracy in these data. The conservative time interpolation did, and
  refinement recovers most of that.
- What the certificate buys is a guarantee no comparator offers here:
  - CVI's finite-grid constraints left convexity violations on every crypto test surface;
  - the spline and SVI violate static arbitrage on nearly every fit.

## 9. Limitations

- **SPX** is one day of delayed, unsynchronized quotes, and W10 was chosen after seeing it.
- **Crypto** comes from cached 5-minute quotes; snapshots are synchronized only up to that
  resolution.
- **Timing** ran on a laptop CPU under the powersave governor. Models were interleaved to share
  its drift.
- **CVI** ran at library defaults and its tuned variants: λ ∈ {0.01, 0.05, 0.2} and 12 or 20
  knots.

## Reproduce

Environment: `uv sync --locked --python 3.12.16` (Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0,
pinned comparators; see [`src/experiments/README.md`](../src/experiments/README.md)). From the
repository root, with the snapshots listed in `data/manifest.csv` under `data/snapshots/`:

```sh
bench() { uv run python -m experiments.benchmark "$@"; }
bench controls && bench calendar
bench run synthetic && bench run crypto-test && bench run spx   # the method, the draft as reference, comparators
bench run crypto-test --models legacy --name crypto-test-legacy  # the first benchmark's rows
bench run crypto-dev --models tuning
bench run crypto-test --models CVI-l0.01,SSVI-free,SVI-pen1-s6 --name crypto-test-tuned
for d in synthetic crypto-test spx crypto-live; do bench run $d --models refined --name $d-refined; done
bench run spx --models wide --name spx-wide
for d in crypto-dev crypto-test synthetic spx; do bench run $d --models slices --name $d-slices; done
taskset -c 2 uv run python -m experiments.benchmark timing
taskset -c 2 uv run python -m experiments.benchmark timing --models smileforge-G8,smileforge-W10,smileforge-W10-smooth-r4 --match spx/ --name timing-wide
bench report
```
