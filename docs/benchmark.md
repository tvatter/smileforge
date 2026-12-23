# Certified volatility-surface fitting: benchmark note

*Status: working note for a later paper. All numbers come from `python -m experiments.benchmark report`,
which writes the full tables and per-snapshot CSVs to `data/results/report/` (not tracked), and from
the paired weekly-block comparisons described in §2. Data snapshots are listed with their SHA-256 in
[`../data/manifest.csv`](../data/manifest.csv).*

## Decision in brief

- **The method (December 2026).** `fit`'s defaults are the configuration chosen in §8a and §8b:
  - the coverage grid built from the quotes: knots at 0 and ±0.5, then doubling out to the most
    extreme quoted z of any expiry;
  - a prior on the roughness $\int f''^2$ of each smile (sd 3), over a weak prior on the shape
    parameters (sd 3);
  - term smoothing that grows with the square root of the gap between expiries (0.35 per
    square-root year, about 0.1 over a month);
  - a start and prior center at the central total variance of each expiry; an expiry quoted on
    one side of the forward only takes the central variance rate w/T interpolated in time from
    the expiries quoted on both sides;
  - four certified slices inserted per gap, repaired when they fail.

  The benchmark labels it `smileforge`, and `smileforge-r0` is the same fit without inserted
  slices. Its results come from runs of the final code (§6). The other comparators do not
  depend on these defaults: their results are those of the earlier run. CVI now follows its
  paper (§8c) and was run again on every dataset. SSVI and the spline were run on the SPX 2025
  test afterwards, on the same observations and designs (§6).
- **Accuracy.** smileforge is closer to the quotes than CVI on every dataset and every held-out
  design, though on SPX 2025 strike blocks both are within 0.0014 half-spreads of the spread.
  Paired per-snapshot differences, smileforge minus CVI, in half-spreads with 95%
  weekly-block-bootstrap intervals:

  | | all | strike blocks | wings | expiries |
  |---|---|---|---|---|
  | SPX 2025 test (126 days) | −0.049 [−0.058, −0.042] | −0.0004 [−0.0008, −0.0002] | −0.272 [−0.333, −0.215] | −0.044 [−0.053, −0.035] |
  | SPX 2025 development (41 days) | −0.072 [−0.089, −0.055] | −0.001 [−0.001, −0.001] | −0.485 [−0.640, −0.332] | −0.042 [−0.052, −0.033] |
  | crypto test (368 snapshots) | −1.249 [−1.319, −1.182] | −0.047 [−0.058, −0.037] | −0.082 [−0.109, −0.054] | −3.04 [−3.20, −2.87] |
  | crypto development (26 snapshots) | −1.676 [−1.852, −1.504] | −0.120 [−0.159, −0.078] | −0.218 [−0.384, −0.084] | −4.04 [−4.43, −3.65] |
  | SPX 2026 (3 snapshots of one day) | −0.22 | −0.20 | −0.48 | −0.16 |

  CVI's SPX gap shrank tenfold once it followed its paper (§8c): its previous rules left SPX
  puts beyond z = −6 outside its knots, and the gap there was most of the old +1.05. What is left
  is mostly in the wings design. On synthetic markets the truth error falls by 88 bp overall [78,
  97], 19 bp on strike blocks [13, 26], 21 bp on wings [11, 32] and 139 bp on expiries [125, 153],
  with intervals from a bootstrap over markets. Every maturity class of both test sets favors
  smileforge; expiries under a week are its weakest on SPX (0.67 half-spreads against 0.76 for
  CVI), 30–90 days on crypto (0.48 against 2.38). The SPX 2025 test was scored once, with the final defaults. The crypto test
  had been scored before, with earlier versions of the method and the previous term scale, but no
  setting was chosen on it. The synthetic markets helped choose the grid and the prior (§8a), so
  they are in-sample for those choices. smileforge is also ahead of SSVI and of the unconstrained
  spline on both test sets, each compared on the targets both models price: by 3.82 [3.58, 4.06]
  and 2.90 [2.53, 3.28] half-spreads on the SPX 2025 test, on every design and maturity class, and
  by 0.87 [0.77, 0.98] and 0.13 [0.08, 0.18] on the crypto test. The spline is ahead in one class,
  30–90 days on crypto (by 0.12 [0.00, 0.25]).
- **Arbitrage.** No smileforge fit failed or was flagged by the independent audit: 704 audited
  surfaces (60 synthetic, 26 + 368 crypto, 121 + 126 SPX 2025, 3 SPX 2026), and every held-out
  fit certified. CVI is flagged on 121 of 368 crypto test surfaces, on all 126 SPX 2025 test
  surfaces and on every SPX 2026 surface, by small margins (worst convexity residual 4×10⁻⁵ on
  SPX 2025, against 0.029 under its previous rules); the spline on every audited surface (583);
  SSVI on none.
- **Speed** (one core of an AMD Threadripper 2990WX, median fit from observations to a certified
  surface): 34 ms on crypto, 36 ms on synthetic markets, 331 ms on SPX 2025 chains of 52–56
  expiries and 838 ms on the SPX 2026 chain of 54, against 447 ms, 473 ms, 6.7 s and 7.0 s for CVI:
  13×, 13×, 20× and 8× faster. SSVI takes 49 ms, 65 ms, 14.6 s (2.1–23.4 s over the seven SPX
  2025 days) and 2.3 s; the spline 4.2 ms, 5.6 ms, 542 ms and 541 ms: faster than smileforge
  except on the SPX 2025 chains.
- **What it costs.**
  - The term scale of 0.35 was chosen on the development sets (§8b). On the crypto test, scored
    afterwards, it costs 0.004 [0.003, 0.005] half-spreads overall and 0.015 [0.010, 0.020] on
    wings (0.208 → 0.223) against the previous 0.5. It is reported as a held-out finding and the
    default was not revised: revising it after the test would contaminate the test.
  - Knots at ±0.5 were needed for every SPX 2026 fit to certify (§8a). On crypto they cost
    +0.018 half-spreads on development strike blocks ([+0.003, +0.036]), from deep-put
    extrapolation. smileforge stays ahead of CVI there.
  - On synthetic outliers SSVI is better (95 bp against 113 on strike blocks and wings).
  - On SPX 2025, 1.7% of the gaps keep no inserted slice and fall back to the plain blend of calls,
    which is arbitrage-free but loses the refinement's accuracy between those expiries.
- **Where simpler models win.**
  - SSVI on surfaces of its own family: 27–29 bp truth RMSE on the smooth and skew SSVI truths,
    against 72 and 40 bp for smileforge. It is correctly specified there. On synthetic expiry
    holdouts it is level with smileforge (−3 bp, [−9, 0]), and per market it is ahead overall
    (−6 bp, [−12.5, −0.5]), although its pooled RMSE is higher (152 bp against 148).
  - CVI under its previous rules on clean synthetic smiles: 31 bp against 33 in the base mode, 25
    against 28 with a missing call wing. Following its paper, CVI scores 34 and 32 there.
  - The unconstrained spline is the fastest fit on crypto and synthetic chains (4 and 6 ms; on
    SPX 2025 chains it takes 542 ms, against 331 for smileforge) and is ahead for 30–90 days on
    crypto, but it violates static arbitrage on every audited surface and prices 93% of
    the crypto and 97% of the SPX 2025 test targets.

## 1. What was compared

| Model | Implementation | Guarantee | Time interpolation |
|---|---|---|---|
| smileforge | this repository, `fit` defaults: coverage grid (h = 0.5), roughness prior (sd 3), term smoothing (0.35 per square-root year), one-sided expiries started from the interpolated central variance rate, 4 inserted slices per gap, repaired when they fail | **continuous certificate**: exact rational check of every slice (positivity, density on each cubic cell, both affine wings) and of adjacent pairs (merged-partition gaps, tail-slope order), inserted slices included | normalized calls at fixed K/F, exact ATM-variance weight (after Gatheral–Jacquier Lemma 5.1), between inserted slices |
| smileforge-r0 | as above, `slices=0` | same certificate | as above, between fitted expiries |
| CVI | vol-surface-cvi @401a12b (an independent implementation), cvxpy 1.8.2, Clarabel 0.11.1, with the paper's rules (§8c): 15 knots per surface evenly in asinh z over every training quote, one at 0; variance linear in z beyond the edge knots; λ = 0.05; up to 5 passes | **finite grid**: linearized butterfly on 50 points per slice (iterated), calendar on 20 points at fixed K/F, positivity on the first expiry | none native; benchmark blend (as smileforge), labeled |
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
- **SPX 2025**: ThetaData end-of-day SPX chains, every trading day of 2025 (247 days; the
  early-close sessions of 3 July, 28 November and 24 December are excluded, their end-of-day
  chains being near empty), 52–57 expiries per day.
  - Development: the 121 days of ISO weeks 1–26 (2 January–27 June). Test: the 126 days from ISO
    week 27 (30 June–31 December). The split falls between ISO weeks, like the blocks of the
    bootstrap, and was committed before any result.
  - Forwards and discount factors come from a robust put–call parity fit on training strikes
    only, as for SPX 2026.
  - The raw quotes stay out of git; derived results may be published.
- **SPX 2026**: three yfinance snapshots of ^SPX on 21 Dec 2026, about 59 listed expiries each.
  - Yahoo quotes are delayed and not synchronized across strikes.
  - There is no date split, so these results are a single-day check.
- **Held-out designs**, grouping calls and puts at the same (K, T):
  - contiguous strike blocks (five folds of four strikes);
  - whole wings (outer 25% of each side);
  - whole interior expiries, dealt round robin into five folds, so each fold holds out about a
    fifth of them, almost always one at a time; the first and last expiries are never held out.

  A test verifies that corrupting held-out quotes leaves preparation and fit bit-identical.
- **Metrics.** The main metric is distance outside the bid–ask spread,
  max(B − P̂, 0, P̂ − A) / max((A − B)/2, ε), with ε equal to half a tick in premium units:
  - SPX: 0.05/0.10 USD ticks;
  - Deribit: 0.0001/0.0005 coin ticks.

  Also reported: share inside the spread, IV error in bp, coverage, reliability counts, and
  common-support figures (targets every model prices).
- **Comparisons.** Paired per-snapshot differences in mean distance, each pair of models on its
  own common support (the targets both price): the statistic is the mean over snapshots of the
  per-snapshot difference, with a 95% percentile interval from 2,000 bootstrap resamples of whole
  ISO weeks (the BTC and ETH snapshots of a date share a block); on synthetic markets, per-market
  differences in truth RMSE with a bootstrap over markets.
- **Tuning.** In the first benchmark each comparator family had an equal budget of four
  configurations, selected on the crypto development dates and frozen in
  [`frozen.json`](../src/experiments/benchmark/configs/frozen.json) before scoring the test dates.
  The tuned choices changed test results by ≤ 0.03 half-spreads, so defaults are reported. CVI
  then ran with its implementation's own rules (`CVI-repo` in the code). It now follows its
  paper, and its one free setting, the knot placement, was chosen like our defaults: four
  candidates fixed in advance, compared on the development sets only (§8c). The
  method itself was chosen on the development dates and synthetic markets (§8a, §8b). The SPX
  2025 test dates were scored only once the defaults were final; the crypto test dates had been
  scored with earlier versions (no choice was made on them) and were scored again with the final
  defaults.

## 3. Reproducibility checks

- The untouched reference reproduced its unit tests and every non-timing number of the regression
  benchmark, to ≤ 10⁻¹⁴ relative.
- Renaming and the certificate changes left those outputs bit-identical.
- Section-3 controls (T = 30/365, 22 training strikes, 3 held out, IV error scale 0.001;
  smileforge is the default fit, which on one expiry has no term smoothing and no inserted slice):

| Control | smileforge | CVI | SVI / SSVI | Spline |
|---|---|---|---|---|
| Event smile, errors at k = −0.1, 0, 0.1 (bp) | +2.19, +13.07, +2.47 (certified) | +0.01, −3.72, +1.32 (previous rules: −0.76, +6.09, +2.55) | −611.8, −1092.3, −495.1 | +22.9, −33.6, +24.4 |
| Smooth SSVI, max abs error (bp) | 0.14 | 0.80 (previous rules: 0.62) | 0.00 | 0.75 |

The event truth IVs at k = −0.1, 0, 0.1 are (0.40080064, 0.44582122, 0.38303962). No convex-in-k family
can get within **269.03 bp**; the fitted SVI and SSVI land on that bound or beyond it. CVI is
closer on the event smile (largest error 3.7 bp against 13.1), smileforge on the smooth slice
(0.14 bp against 0.80), where SVI and SSVI are exact. The table is from reruns of `bench
controls` on 23 Dec 2026, in which the other comparator columns reproduced the first run
exactly.

## 4. Certificate audit

The certificate was checked against Gatheral–Jacquier §§2–5; details are in
[`certificate.md`](certificate.md). The audit settled these points:
- **Rejection outcomes.** A rejection is either a `Violation`, which carries the check, the slice
  and a strike k (an exact witness on a cell, ±∞ for reversed tail slopes, the end knot for a
  failed wing, which is not a witness), or `Inconclusive` (subdivision depth exhausted). Neither
  builds a `Surface`. The certificate is sound but not complete: a rejection is not a proof of
  arbitrage.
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
order at fixed K/F: v(K_i, T_j) T_j ≤ v(K_i F_{j+1}/F_j, T_{j+1}) T_{j+1}. The solver uses F only
in that shift, so giving every slice F = 1 makes the shift zero and yields the paper's
convention, and changes nothing else (the vega weights keep the true forward, which cancels in
their per-expiry normalization). The benchmark's CVI does this (§8c). We fitted identical
normalized smiles (weekly expiries, event shape) with forwards exp(μT), across 10 seeds, and
scored at common k:

| Case | CVI RMSE (bp, median) | fixed-k crossings at pillars (median) | audit calendar flags at fixed x (median) | failures |
|---|---|---|---|---|
| repository rules, flat F | 15.3 | 143 | 70 | 0/10 |
| repository rules, sloped F, μ = 0.3 | 15.2 | 217 | 70 | 0/10 |
| repository rules, sloped F, μ = 1.0 | 49.8 | 360 | 182 | 1/10 (solver error) |
| repository rules with F = 1 (any F) | 15.3 | 143 | 70 | 0/10 |
| CVI as in its paper (§8c; any F) | 30.5 | 0 | 0 | 0/10 |
| smileforge, default fit (any F) | 18.6 | 0 | 0 | 0/10 |

The rows come from a rerun on 23 Dec 2026 (`20261223-095909-cvip-test-696c`), in which the
earlier CVI rows reproduced exactly; `bench calendar` runs the default fit.

The magnitudes are small (worst crossing below 4×10⁻⁴ in total variance). Under the repository's
rules, even with flat forwards, crossings occur between the 20 constrained points; with steep
forward slopes the fixed-strike convention costs accuracy and adds crossings at fixed k. F = 1
removes the dependence on the forwards but not the crossings; CVI as in its paper has almost
none (a mean of 3.7 pillar crossings and 5.4 audit flags over the 10 seeds, 3×10⁻⁶ at worst),
probably because its knots, and so its 20 calendar points, span only the quoted strikes rather
than z ∈ [−6, 6]. It is less accurate on these quotes (30.5 against 15.3 bp). We have not
isolated the cause; the likeliest is that its edge knots, where the convexity is set to zero,
sit at the outermost quotes of this non-convex event smile. These observations concern the
implementation, not the paper.

## 6. Results

The runs (rx ids on the workstation; accuracy runs with 12–16 worker processes and one BLAS thread
each, timings in separate single-core runs):
- the default and `smileforge-r0` on synthetic markets, crypto development and SPX 2026,
  `smileforge-r0` on crypto test, and the timings of §6 (Speed):
  `20261223-053952-pr10-rerun-13c9`;
- the default, and CVI under its previous rules, on the SPX 2025 and crypto test sets, run once:
  `20261223-035326-spx25-test-ac07`;
- SSVI and the spline on the SPX 2025 test, with their fit times on its timing days:
  `20261223-081937-spx25-comparators-5b67`; their paired comparisons with the default:
  `20261223-095449-spx25-comparators-analysis-ac37`;
- SPX 2025 development: the default `20261223-034337-spx25-checks2-d318`, CVI under its previous
  rules on every third day `20261223-030311-spx25-dev2-4dd5` and `20261223-031737-spx25-dev3-1af5`,
  the sweeps of §8b `20261223-023619-spx25-dev-50f1` and `20261223-030311-spx25-dev2-4dd5`;
- the comparators on synthetic markets, crypto and SPX 2026: `20261223-005248-final-accuracy-1254`,
  timings `20261223-013504-final-timing-407e`; CVI's rows there are those of its previous rules
  (`CVI-repo`), kept for reference;
- CVI as in its paper (§8c): the knot placements on the development sets
  `20261223-083038-cvip-dev-5a9e`; the chosen one on the test sets, synthetic markets and SPX
  2026, run once, with the calendar check, the controls and its timings:
  `20261223-095909-cvip-test-696c`; where its audit flags sit, its wings and 50 passes (§8c):
  `20261223-113949-cvi-diag-d9cc`.

The tables pool all held-out targets; the paired differences average per snapshot first, so the
two differ slightly.

![held-out error against fit latency](figures/error_vs_latency.png)

*Latency is the single-core median from the timing runs (interleaved, 15 repetitions); bars run to
p95. Error is the held-out mean over all splits: truth RMSE for synthetic data, distance outside
the spread for markets. The SPX panel is SPX 2026, the one chain all comparators were timed on.
The figure predates §8c: its CVI point is CVI under its previous rules.*

**SPX 2025 test** (126 days, 3.1 million held-out targets per model). Columns:
- coverage: share of targets the model prices;
- inside: share inside the spread over all targets, with unpriced targets counted as outside;
- mean distance and IV MAD: on common support (targets every model prices);
- by split: mean distance per held-out design, over all priced targets.

All columns pool the targets of every snapshot.

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **smileforge** | 1.00 | 0.86 | 0.15 | 0.00 | 0.29 | 0.35 | 3.4 |
| CVI | 1.00 | 0.83 | 0.19 | 0.00 | 0.56 | 0.40 | 4.1 |
| SSVI | 1.00 | 0.13 | 3.94 | 3.49 | 7.42 | 3.67 | 49.7 |
| Spline | 0.97 | 0.72 | 3.03 | 0.04 | 0.47 | 6.71 | 6.8 |

The common support of the four models is 97.25% of the targets, in effect those the spline
prices. Over all targets, which smileforge and CVI both price in full, their mean distances are
0.19 and 0.24 and their IV MADs 3.6 and 4.3 bp. Under its previous rules (`CVI-repo`, the same
days, scored before §8c) CVI had 0.63 inside, 1.23 mean distance (0.85 / 2.82 / 1.22 by design)
and 6.5 bp on the 99.97% it priced.

Per-snapshot mean distance in half-spreads, averaged over snapshots, by held-out design and by
time to expiry, each model over the targets it prices (all but 4 for smileforge and 21 for CVI);
CVI minus smileforge on the targets both price, with 95% weekly-block intervals; share inside the
spread, pooled over all targets. The note's tables use these per-snapshot means:

| | smileforge | CVI | CVI − smileforge | inside, smileforge / CVI |
|:--|--:|--:|--:|--:|
| all | 0.188 | 0.237 | +0.049 [+0.042, +0.058] | 86.5% / 83.2% |
| strike blocks | 0.001 | 0.001 | +0.0004 [+0.0002, +0.0008] | 99.7% / 99.6% |
| wings | 0.288 | 0.560 | +0.272 [+0.215, +0.333] | 73.8% / 56.3% |
| expiries | 0.354 | 0.397 | +0.044 [+0.035, +0.053] | 76.2% / 73.2% |
| < 7 days | 0.672 | 0.761 | +0.089 [+0.064, +0.116] | |
| 7–30 days | 0.326 | 0.342 | +0.016 [+0.012, +0.022] | |
| 30–90 days | 0.152 | 0.184 | +0.033 [+0.020, +0.045] | |
| 90 days–1 year | 0.075 | 0.149 | +0.074 [+0.061, +0.088] | |
| > 1 year | 0.027 | 0.144 | +0.116 [+0.105, +0.128] | |
| \|z\| ≤ 6 | 0.189 | 0.243 | +0.054 [+0.048, +0.061] | |
| \|z\| > 6 | 0.182 | 0.214 | +0.032 [+0.002, +0.066] | |

Under its previous rules CVI was +1.047 [+0.962, +1.127] behind overall, +0.377 [+0.343, +0.409]
on \|z\| ≤ 6 and +4.67 [+4.44, +4.89] beyond, where it priced at the variance of its last knot,
z = −6 (0.040 inside the spread there).

The same per-snapshot means for SSVI and the spline, each over the targets it prices, and its
paired difference against smileforge on the targets both price: all but 21 for SSVI, 97.25% for
the spline. On the spline's targets smileforge scores 0.151 overall, 0.001 / 0.159 / 0.306 on
strike blocks / wings / expiries and 0.338 / 0.300 / 0.144 / 0.037 / 0.004 by time to expiry.
Inside: share of all targets, unpriced ones counted as outside:

| | SSVI | SSVI − smileforge | Spline | Spline − smileforge | inside, SSVI / Spline |
|:--|--:|--:|--:|--:|--:|
| all | 4.011 | +3.823 [+3.580, +4.057] | 3.049 | +2.898 [+2.530, +3.278] | 13.2% / 72.1% |
| strike blocks | 3.498 | +3.497 [+3.264, +3.719] | 0.036 | +0.036 [+0.029, +0.043] | 14.1% / 93.0% |
| wings | 7.423 | +7.135 [+6.735, +7.507] | 0.467 | +0.309 [+0.271, +0.345] | 6.9% / 56.3% |
| expiries | 3.676 | +3.322 [+3.095, +3.534] | 6.754 | +6.448 [+5.614, +7.311] | 13.8% / 54.6% |
| < 7 days | 3.338 | +2.666 [+2.418, +2.891] | 38.039 | +37.701 [+29.552, +46.740] | |
| 7–30 days | 3.444 | +3.118 [+2.912, +3.337] | 2.577 | +2.276 [+1.732, +3.097] | |
| 30–90 days | 3.895 | +3.743 [+3.464, +4.002] | 1.649 | +1.505 [+1.289, +1.753] | |
| 90 days–1 year | 4.887 | +4.811 [+4.463, +5.159] | 0.970 | +0.933 [+0.787, +1.075] | |
| > 1 year | 2.899 | +2.872 [+2.549, +3.193] | 0.198 | +0.194 [+0.168, +0.219] | |

The spline prices 99.7% of the strike-block targets, 98.0% of the expiry targets and 84.6% of the
wing targets; 87% of the targets under 7 days. Its error under 7 days comes from held-out
expiries: 148 half-spreads on those under a week (84 on the median day), against 0.02 on strike
blocks and 0.52 on wings of the same class.

- **Certification.** All 1,638 smileforge fits certified (126 full fits and 1,512 held-out
  fits). CVI failed none; every solve was optimal. 300 of its 1,638 fits met the solver's 10⁻⁶
  convergence test within 2–4 passes, 187 at the fifth, and 1,151 stopped at the 5-pass cap. It
  is flagged by the audit on all 126 full surfaces (the stored run audited 125 of them, see †
  under the reliability table): calendar order on 126, at a median 788 of about 86,500 checks
  (0.9%) by at most 8.5×10⁻⁵, and convexity on 85, at a median 6 of about 87,000 checks, by at
  most 4×10⁻⁵. At a tolerance of 10⁻⁶ instead of 10⁻¹⁰, 83 surfaces still fail; at 10⁻⁵, 17; at
  10⁻⁴, none. Under its previous rules convexity failed on the 125 surfaces audited, at a median
  720 checks (0.8%) by up to 0.029, with a largest negative mass of 2.6% (2.9% at worst).
  smileforge's worst audit residual is 5×10⁻¹³. No SSVI or spline fit failed. No SSVI surface is
  flagged (worst residual 5×10⁻¹¹, on calendar order). The spline is flagged on all 126 full
  surfaces, on slope, convexity and calendar order each: convexity on the median surface at
  about 4,570 of about 87,000 checks (5.2%), with a largest negative mass of 12% (405% at
  worst), slopes outside [−1, 0] by up to 3.0 and calendar order by up to 0.056.
- **Inserted slices.** On the full fits, 716 of about 6,800 gaps needed a repaired slice and 115
  (1.7%) kept none; 39% of the days have at least one such gap. Those gaps fail on calendar order,
  a few on butterfly.
- **Development.** On the 121 development days the default scores 0.166 overall (0.001 / 0.298 /
  0.302 on strike blocks / wings / expiries; per-snapshot means). CVI was run on every third day
  (41, `spx-dev3`), where it chose its knot placement (§8c). On those days CVI minus smileforge is
  +0.072 [+0.055, +0.089]: development and test agree. Under its previous rules, on the same 41
  days and 11 more January days, it was +0.921 [+0.691, +1.127].
- **Speed** (one core, every 18th test day, 7 days of 52–56 expiries; the default the median of
  three fits after a warm-up, CVI one fit after a warm-up): smileforge 331 ms (306–511); CVI 6.7 s
  (6.2–7.2), 8.9 s (8.0–11.1) under its previous rules.
  Certifying the fitted slices alone, from a cold cache, takes 40 ms (38–41); the fit also
  certifies the inserted slices, and the whole published surface (236–276 slices) takes 160–190
  ms on its own (measured on one core of an Intel Core Ultra 9 285H, where the fitted slices
  take 35–38 ms), most of the fit. Over every 6th test day (21 days) the default's median is
  324 ms (261–639). On the same 7 days and the same core, in a later run, the median of three
  fits after a warm-up: SSVI 14.6 s (2.1–23.4), spline 542 ms (475–624).

**Crypto test dates** (368 snapshots, 232k held-out targets per model; same pooled columns; the
note reports per-snapshot means, e.g. 0.289 overall and 0.569 on expiries for smileforge):

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **smileforge** | 1.00 | 0.77 | 0.28 | 0.07 | 0.22 | 0.55 | 26.0 |
| smileforge-r0 | 1.00 | 0.61 | 1.57 | 0.07 | 0.22 | 3.56 | 42.4 |
| CVI | 1.00 | 0.60 | 1.59 | 0.12 | 0.30 | 3.53 | 45.5 |
| SVI | 1.00 | 0.69 | 1.58 | 0.67 | 1.92 | 3.06 | 33.2 |
| SSVI | 1.00 | 0.36 | 1.16 | 1.02 | 1.34 | 1.26 | 90.2 |
| Spline | 0.93 | 0.67 | 0.42 | 0.12 | 0.45 | 0.76 | 30.9 |

Paired per-snapshot differences against smileforge, on common support, with 95% intervals from a
weekly block bootstrap (positive favors smileforge):
- CVI: +1.249 [+1.182, +1.319] overall; +0.047 [+0.037, +0.058] on strike blocks, +0.082
  [+0.054, +0.109] on wings, +3.04 [+2.87, +3.20] on expiries. By time to expiry: +0.40 under 7
  days, +1.19 for 7–30 days, +1.90 for 30–90 days, +1.07 for 90 days–1 year, every interval above
  zero. Under its previous rules: +1.249 overall and +0.112 [+0.088, +0.135] on wings; crypto
  quotes lie within |z| ≲ 8, so the knot range mattered little. On BTC alone (184 snapshots):
  +1.402 [+1.343, +1.460] overall, +0.052 [+0.038, +0.067] on strike blocks, +0.105 [+0.061,
  +0.149] on wings, +3.37 [+3.23, +3.52] on expiries.
- SSVI: +0.874 [+0.767, +0.981] overall; +0.953 [+0.834, +1.073] on strike blocks, +1.115
  [+0.987, +1.251] on wings, +0.712 [+0.627, +0.799] on expiries; every maturity class above
  zero (+0.78 to +0.92).
- Spline (on the 93% of targets it prices): +0.134 [+0.084, +0.180] overall; +0.068 [+0.056,
  +0.082] on strike blocks, +0.258 [+0.220, +0.298] on wings, +0.191 [+0.082, +0.296] on
  expiries. By time to expiry: +0.24 under 7 days, +0.13 for 7–30 days, +0.33 for 90 days–1
  year, but −0.124 [−0.252, −0.003] for 30–90 days, where the spline is ahead.
- smileforge-r0: +3.07 on expiries, 0 elsewhere. Without inserted slices, expiry holdouts are
  about as poor as CVI's.
- The previous default (term scale 0.5, run before the change): −0.004 [−0.005, −0.003] overall,
  −0.015 [−0.020, −0.010] on wings (see Decision in brief).

**Crypto development dates** (26 snapshots; pooled, strike blocks / wings / expiries): smileforge
0.13 / 0.24 / 0.49, CVI 0.25 / 0.49 / 4.54 (0.21 / 0.41 / 4.54 under its previous rules), spline 0.11 / 0.36 / 0.69, SSVI 1.42 / 1.72 / 1.52.
The spline's edge on development strike blocks comes from the 9% of targets it does not price; on
common support smileforge is ahead by 0.05 [0.02, 0.08].

The full stratified tables are in `data/results/report/RESULTS.md` after running the report.

**SPX 2026, 21 Dec 2026** (3 snapshots, 76k held-out targets per model; same columns):

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **smileforge** | 1.00 | 0.72 | 1.15 | 0.31 | 0.88 | 2.16 | 3.1 |
| smileforge-r0 | 1.00 | 0.69 | 1.20 | 0.31 | 0.88 | 2.24 | 3.4 |
| CVI | 0.97 | 0.63 | 1.34* | 0.51 | 1.35 | 2.31 | 3.9* |
| SVI | 1.00 | 0.17 | 5.00 | 2.81 | 15.72 | 6.35 | 18.6 |
| SSVI | 1.00 | 0.06 | 9.50 | 8.64 | 13.99 | 9.42 | 47.7 |
| Spline | 0.97 | 0.41 | 3.41 | 0.80 | 1.99 | 6.43 | 8.8 |

smileforge is best on each design; with three snapshots of one day, no interval is given.
\*One CVI fit (an expiry holdout) failed inside the solver ("Parameter value must be real", a
NaN in its linearized butterfly update), so CVI prices 97% of the targets. Its mean distance and
IV MAD are on the 94.5% that every model prices, where smileforge scores 1.13 and 3.0 bp. Under
its previous rules CVI had 1.00 / 0.49 / 2.94 / 1.92 / 5.07 / 3.61 / 5.6.

**Synthetic** (60 markets; truth IV RMSE in bp, by held-out design):

| model | expiries | strike blocks | wings | inside |
|:--|--:|--:|--:|--:|
| **smileforge** | 221 | 55 | 97 | 0.89 |
| smileforge-r0 | 346 | 55 | 97 | 0.72 |
| CVI | 351 | 87 | 125 | 0.68 |
| SVI | 1821 | 253 | 218 | 0.77 |
| SSVI | 217 | 75 | 118 | 0.86 |
| Spline | 384 | 146 | 300 | 0.70 |

The interior-expiry RMSE is dominated by the event truth: no time interpolation can recover a jump
between two listed expiries. On strike blocks and wings together:
- by mode (smileforge / CVI / SSVI): base 33 / 34 / 83, missing call wing 28 / 32 / 75, sparse
  wings 32 / 37 / 82, outliers 113 / 172 / 95. SSVI holds outliers better. Under its previous
  rules CVI was best on clean smiles (base 31, missing call wing 25, sparse 34, outliers 211);
- by truth family: SSVI is best on its own families (smooth 27 bp, skew 29, against 72 and 40 for
  smileforge), where it is correctly specified. On the event family smileforge is best (78 bp),
  then CVI (97; 118 under its previous rules) and SSVI (144).

Paired per-market differences in truth RMSE against smileforge (bootstrap over markets): SSVI −6.2
[−12.5, −0.5] bp overall (SSVI ahead, although its pooled RMSE, 152 bp, is above smileforge's 148),
−3.4 [−9.4, +0.1] on expiries, +11.8 [−0.7, +24.1] on strike blocks, +11.1 [−9.5, +32.7] on wings;
Spline, on the 96% of targets it prices, +124 [+106, +143] overall, +60 on strike blocks, +134 on
wings, +152 on expiries.

**Reliability and guarantee scope** (all attempted fits; audit = full fits flagged on bounds,
slope, convexity or calendar on the common grid, tolerance 10⁻¹⁰; fits / failed / audit-flagged):

| | synthetic | crypto test | SPX 2025 test | SPX 2026 | worst audit violation (crypto test) |
|---|---|---|---|---|---|
| smileforge, smileforge-r0 | 780 / 0 / 0 of 60 | 4784 / 0 / 0 of 368 | 1638 / 0 / 0 of 126 | 39 / 0 / 0 of 3 | 5×10⁻¹³ (rounding) |
| CVI | 780 / 0 / 12 of 60 | 4784 / 0 / 121 of 368 | 1638 / 0 / 126 of 126† | 39 / 1 / 3 of 3 | convexity 9×10⁻⁶, calendar 8×10⁻⁶ |
| CVI, previous rules | 780 / 3 / 45 of 60 | 4784 / 0 / 368 of 368 | 1638 / 1 / 125 of 125† | 39 / 0 / 3 of 3 | convexity 0.013 |
| SVI | 780 / 0 / 41 of 60 | 4784 / 0 / 362 of 368 | – | 39 / 0 / 3 of 3 | convexity 1.1, calendar 0.95 |
| SSVI | 780 / 0 / 0 of 60 | 4784 / 0 / 0 of 368 | 1638 / 0 / 0 of 126† | 39 / 0 / 0 of 3 | rounding |
| Spline | 780 / 0 / 60 of 60 | 4784 / 0 / 368 of 368 | 1638 / 0 / 126 of 126† | 39 / 0 / 3 of 3 | convexity 8.0 |

†The runs audited 125 of the comparators' 126 SPX 2025 test surfaces. On 17 December two
expiries have fewer than five training quotes; CVI, SSVI and the spline skip them, and the audit,
whose grid then took the ATM vols of every expiry, failed on their surfaces, which were recorded
without an audit. The grid now takes the ATM vols of the fitted expiries (`pillar_sigma`), and
that surface was audited again for CVI as in its paper (flagged: convexity at 49 checks by up to
6×10⁻⁷, calendar order at 1,240 by up to 9×10⁻⁶; rx `20261223-113949-cvi-diag-d9cc`), SSVI (not
flagged) and the spline (flagged on slope, convexity and calendar order, by up to 1.6, 0.62 and
0.056), the last two in a one-day run of the full fit on the hub, in the locked environment. CVI
under its previous rules was not audited again on that day.

Further reliability notes:
- On the development dates, too, no smileforge fit failed or was flagged (338 crypto fits, 26
  audited; 1,573 SPX 2025 fits, 121 audited); CVI was flagged on 8 of 26 crypto surfaces (all 26
  under its previous rules) and on all 32 of its SPX 2025 development surfaces that were audited
  (of 41: the audit failed on the other 9, see † above; they were not audited again), and SVI on
  24 crypto surfaces.
- CVI stopped at its 5-pass cap without meeting its 10⁻⁶ convergence test on 3,794 of 4,784
  crypto test fits, 33 of 38 SPX 2026 fits and 18 of 780 synthetic fits (4,696, 39 and 264 under
  its previous rules); every solve it finished was optimal. The paper's examples stop after the
  second pass.
- SVI reported solver flags on 29 crypto test fits, 358 of 780 synthetic fits and 28 of 39 SPX
  2026 fits.
- The spline leaves 3–9% of targets unpriced, outside its fitted domain; they count as failures
  in "inside".
- No failed fit was ever replaced by a previous surface.
- **Inserted slices.** smileforge repairs an inserted slice that fails; a gap whose slices still
  fail keeps none and falls back to the plain blend of calls, which is arbitrage-free. On the full
  fits:

  | | gaps | repaired | kept no slice |
  |---|--:|--:|--:|
  | synthetic | 660 | 1 | 0 |
  | crypto development | 188 | 3 | 0 |
  | crypto test | 3,184 | 28 (0.9%) | 1 (0.03%) |
  | SPX 2025 development | 6,505 | 464 (7.1%) | 70 (1.1%) |
  | SPX 2025 test | 6,833 | 716 (10%) | 115 (1.7%) |
  | SPX 2026 | 159 | 38 (24%) | 7 (4.4%) |

  Gaps are counted from the expiries quoted in the strike-block designs, so the SPX 2025 counts
  are close approximations. Gaps that keep no slice fail on calendar order, a few on butterfly.

**Speed** (rx `20261223-053952-pr10-rerun-13c9` for smileforge, `20261223-013504-final-timing-407e`
for the comparators, whose code is unchanged, and `20261223-095909-cvip-test-696c` for CVI as in
its paper, timed alone on the same inputs: one process pinned to one core of an AMD Ryzen
Threadripper 2990WX workstation, schedutil governor, Python 3.12.11, NumPy 2.3.5, SciPy 1.17.0, one
BLAS thread; median ms over 15 interleaved repetitions, p90 in parentheses, from observations to a
usable surface; inputs: three crypto snapshots, three synthetic markets and the first SPX 2026
snapshot, 54 expiries; SPX 2025 above):

| model | crypto | synthetic | SPX 2026 |
|:--|--:|--:|--:|
| **smileforge** | 34 (34) | 36 (38) | 838 (857) |
| smileforge-r0 | 10.3 (10.4) | 11.1 (11.7) | 466 (469) |
| CVI | 447 (485) | 473 (514) | 6,992 (7,099) |
| SVI | 1,654 (1,815) | 432 (6,851) | 55,273 (56,790) |
| SSVI | 49 (50) | 65 (151) | 2,348 (2,523) |
| Spline | 4.2 (4.5) | 5.6 (5.8) | 541 (570) |

smileforge is 13×, 13× and 8× faster than CVI; without inserted slices, 43×, 43× and 15×. Under
its previous rules CVI took 537 (577), 592 (714) and 9,120 (9,682) ms.

Other timing results:
- **Certificate.** The `certify` timing covers the fitted slices only, from a cold cache: 5–6 ms
  on crypto and synthetic fits, about half of the unrefined fit; 44 ms on SPX 2026 (9% of the
  unrefined fit); 40 ms on SPX 2025. The refined fit also certifies the inserted slices. Certifying
  the whole published surface, four to five times as many slices at about the same cost per
  slice, takes 21–25 ms on crypto and synthetic fits and 160–190 ms on SPX 2025 (one core of an
  Intel Core Ultra 9 285H, where the fitted slices take 4.7–5.4 and 35–38 ms): most of the refined
  fit.
- **Queries.** 10,000 strikes cost 1.4–2.3 ms at an expiry and 7.1–8.6 ms between expiries for
  smileforge, where each price is inverted from blended calls; 0.6–5.9 ms for the native
  SSVI/SVI/spline models; 53 ms for CVI with the benchmark blend (8 ms at an expiry).
- **External audit.** Timed separately, at 14–87 ms on smileforge surfaces.
- **First call** in a fresh process: about 520–540 ms for imports and preparation, after which
  smileforge's first fit takes 35–40 ms (14 ms without inserted slices).
- **Sequential updates and warm starts**, over 12 successive synthetic markets:

  | variant | ms per update | Newton steps | truth RMSE (bp) |
  |---|---|---|---|
  | cold start | 37.9 | 5 | 11.3 |
  | numerical start only | 36.7 | 4.2 | 11.3 |
  | prior center only | 37.1 | 5 | 11.5 |
  | both (`previous`) | 36.6 | 4.3 | 11.5 |

  Warm starts save about one Newton step, which the inserted slices dwarf. Centring the prior on
  the previous surface is a statistical choice; it slightly hurt here on independent draws. No
  speed-up is claimed.

## 7. Why each approach wins where it does

- **Between expiries.** Blending normalized calls of two expiries with one weight for all strikes
  is arbitrage-free. But in the wings the blended price is dominated by the later expiry's. Held-out
  interior expiries were therefore biased upward by 100–500 bp in the wings, for smileforge and for
  CVI under the same blend, even on smooth SSVI truth.
  - Certified refinement interpolates ATM total variance and shape in time and certifies the new
    slices. A minimal, center-weighted correction keeps wing slopes ordered; without it about half
    the gaps fail tail order.
  - With refinement, crypto test expiry holdouts fall from 3.56 (smileforge-r0) to 0.55
    half-spreads, against 0.76 for the spline and 3.53 for CVI.
  - More slices per gap help steadily. In the first benchmark, with an earlier version of the
    method on the crypto test dates, expiry holdouts scored 0.91, 0.68 and 0.59 half-spreads with
    one, two and four slices: two instead of four lose 0.10 (95% CI [0.07, 0.13], weekly block
    bootstrap; the same on the development dates) for a fifth to a quarter of the time. Four
    stays the default. On SPX, with dense expiries, the slice count changes nothing.
  - On SPX, where expiries are dense, refinement matters less (2.24 → 2.16 on SPX 2026 expiry
    holdouts). There the residual expiry error
    is shared by all models and includes the forward and discount interpolated for the missing
    expiry.
- **Missing wings and outliers.** smileforge's Huber loss, priors and term smoothing keep shapes
  stable. CVI's QP fits the quotes it is given closely: close to smileforge in clean data (best
  there under its previous rules), worst under outliers.
  The spline extrapolates freely: 300 bp in synthetic wings and arbitrage in every fit.
- **Parametric fit.** SSVI is unbeatable when the truth is SSVI, as a correctly specified model
  should be, and poor otherwise: 9.5 half-spreads on SPX 2026, 3.9 on the SPX 2025 test, and a
  269 bp floor on the event smile.
- **Knot range.** With the fixed knots of the first benchmark, the best range depended on the
  market: narrower on crypto, wider on SPX, whose puts extend to z ≈ −26 ATM standard deviations;
  moving the last put knot from −3.5 to −6 halved the SPX wing error. The coverage grid reads the
  range off the quotes instead, and on SPX 2026 wings scores 0.88 half-spreads against 2.22 for
  the widest fixed grid of the earlier run, without being chosen on that day.

## 8a. Choosing the grid and the prior

This choice predates the SPX 2025 data; SPX in this section is SPX 2026. The term scale it
mentions was revised in §8b.

On the crypto development dates (26 snapshots) and the synthetic markets, 61 configurations
crossed knot grids with prior structures, all with term smoothing and four inserted slices:

- grids built from the quotes, with knots at 0 and ±h (h = 0.5 or 1), then doubling, or a ladder
  of rungs, out to an outer knot per side at the median or the maximum over expiries of each
  expiry's most extreme quoted z, rounded up to 2, 3, 4, 6, 8, 12, 16, 24 or 32;
- independent priors on the shape parameters, or a roughness prior on each shape over a weak
  independent prior (sd 3): squared jumps of f'' between knots (the squared analog of CVI's
  penalty), $\int f''^2$, or squared differences of adjacent secant slopes, each at sd 0.3, 1
  and 3.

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
  CVI's best variant on every design (CVI: 0.20 / 0.38 / 4.5, unrefined). CVI then ran under its
  implementation's rules (§8c).

The package keeps only the chosen form: `coverage_grid` with doubling spacing and the $\int f''^2$
prior. The other penalties and the ladder spacing were exploration code and are not kept. The
choice was made on development dates. Confirming it on SPX forced one change, below; the crypto
test dates played no part in it.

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


## 8b. SPX 2025 development: the scales and the one-sided start

On the 121 SPX 2025 development days and the 26 crypto development dates, one setting at a time
moved around the defaults of §8a (h = 0.5, roughness sd 3, term scale 0.5 per square-root year).
The sweep ran before the one-sided start (below) was in place; with it, the chosen term scale
0.35 against 0.5 is −5.3 on SPX development and +1.5 on crypto development, over all designs
(last bullet). The sweep set in the code now moves around the default 0.35, so it does not
reproduce this table.
Paired per-snapshot differences in mean distance, variant minus reference, in 10⁻³ half-spreads
with 95% weekly-block intervals; the last column counts the SPX gaps left without inserted slices,
per day:

| change | SPX, all | SPX, wings | crypto, all | crypto, wings | SPX gaps |
|:--|--:|--:|--:|--:|--:|
| h = 0.375 | −3.0 [−15.6, +10.1] | −25.2 [−140.0, +92.5] | +7.6 [−1.1, +17.2] | +18.0 [−24.7, +62.1] | 0.91 |
| h = 0.75 | +4.8 [−7.6, +18.0] | +22.3 [−92.8, +143.5] | +5.0 [−4.2, +13.7] | +19.5 [−27.4, +65.7] | 1.12 |
| roughness sd 1.5 | −0.5 [−1.1, +0.1] | −2.2 [−7.6, +2.7] | −1.9 [−5.0, +1.1] | −3.4 [−12.3, +6.4] | 0.85 |
| roughness sd 6 | +0.2 [−0.2, +0.5] | +2.5 [+1.0, +4.1] | +1.8 [−0.0, +4.4] | +2.1 [−0.6, +4.7] | 0.87 |
| term 0.125 | −4.1 [−13.9, +3.6] | −34.6 [−81.2, +13.4] | +18.5 [+7.7, +29.4] | +50.7 [+30.8, +72.9] | 0.13 |
| term 0.25 | −9.2 [−15.1, −4.8] | −69.3 [−95.2, −43.7] | +4.0 [−0.9, +9.3] | +11.6 [+2.8, +20.2] | 0.38 |
| term 0.35 | −6.5 [−9.7, −3.9] | −49.8 [−64.8, −34.7] | +1.5 [−1.2, +4.3] | +5.2 [+0.3, +9.7] | 0.58 |
| term 1 | +16.5 [+12.6, +21.3] | +137.9 [+107.8, +166.9] | +2.5 [−5.4, +9.4] | +11.7 [−5.5, +29.6] | 2.50 |
| reference | 177 | 348 | 282 | 232 | 0.77 |

- **Grid spacing and roughness.** Neither moves the error over all designs by 0.01 half-spreads.
  h = 0.75 costs SPX strike blocks (+1.7 [+1.0, +2.5]) and expiries (+3.4 [+1.1, +6.6]) and leaves
  more gaps without slices; h = 0.375 adds knots for no clear gain. Both stay.
- **Term scale.** The two markets pull apart. The coupling weight is 1/τ², so a smaller term
  scale smooths more: SPX, with dense expiries and tight quotes, prefers more smoothing across
  expiries, crypto less. 0.35 keeps most of the SPX gain of 0.25 at less than half its cost
  on crypto wings; 0.125 costs crypto everywhere, 1 costs SPX wings. The default became 0.35,
  about 0.1 over a month.
- **One-sided start.** An expiry quoted on one side of the forward only (on SPX, a far expiry
  with a single deep put) took its start and prior level from that quote. On 2025-01-10, with the
  707-day expiry held out, the 1,071-day slice then carried the long end to 47% ATM vol against
  13–16% quoted. Such an expiry now takes the central variance rate w/T interpolated in time from
  the two-sided expiries. Over the SPX development days the > 1 year error fell from 0.180 to
  0.090 half-spreads (term scale 0.5 in both); crypto development is unchanged.
- **Both changes together** (the final default against the same fit with term scale 0.5, both
  with the one-sided start): SPX development −5.3 [−7.1, −3.5] overall and −49.8 [−64.9, −34.8]
  on wings, 0.58 gaps without slices per day against 0.77; crypto development as in the table
  (the one-sided start changes nothing there). On the replay's synthetic markets the truth RMSE falls
  (smooth 13.1 → 12.8 bp, sparse 32.6 → 25.7, event 13.7 → 13.4, outliers 16.8 → 16.3).

The SPX 2025 test was scored only after this choice, once (§6); the crypto test, scored before
with earlier versions, was scored again with the final defaults.

## 8c. CVI as in its paper

The first runs used CVI with the rules of its implementation, vol-surface-cvi, which is not the
author's. Three of those rules depart from the paper (Deschâtres, *Convex volatility
interpolation*, Risk, February 2026), and the benchmark's CVI now follows the paper on each (the
previous rules stay in the code as `CVI-repo`):

- **Knot range.** The implementation's tests place 20 knots evenly on z ∈ [−6, 6], with
  z = k/(σ*√T). The paper asks for knots wide enough "to include all the listed strikes targeted
  for fitting", with one at z = 0. SPX puts reach z ≈ −36, so most short-dated puts lay beyond
  the last knot. CVI now builds its knots per surface from the training quotes, from the lowest
  to the highest quoted z of any expiry.
- **Beyond the knots.** The implementation clamps z to the knot interval, so quotes beyond it
  were fitted, and held-out targets priced, at the edge knot's variance. The paper extrapolates
  the variance linearly beyond the edge knots, where its convexity is zero, and leaves quotes
  outside the knots out of the least-squares and below-bid penalties. Both are now done (with
  knots over every quote, nothing is left out).
- **Calendar convention.** The paper's eq. (1) orders total variance at fixed K/F; the
  implementation at a fixed absolute strike (§5). Every slice is now given F = 1, the only use
  the solver makes of F.

The rest is the implementation's: its objective (least squares on the mid with weights
1/(ask − bid)² in variance, vega-weighted above-ask and below-bid penalties on one-sided quotes,
total variation of the normalized convexity at λ = 0.05, the paper's value) and its iteration, a
first solve without the linearized butterfly constraints, then up to four linearized solves
with a 10⁻⁶ convergence test; the paper's examples run one. Its discretized constraints are
denser than the paper's 20 strikes: butterfly at 50 points per slice, calendar at 20,
positivity at 100 points of the first expiry, evenly in z between the edge knots. A fit whose
last solve fails now counts as failed; the solver would return the previous pass's weights.

**Knot placement.** The paper fixes neither the number of knots ("typically up to the
mid-to-high teens for highly liquid assets"; 20 in its SPX example) nor their spacing ("evenly
spaced knots provide a simple initial approach, increasing knot density near-the-money better
captures variations in variance convexity"). Four candidates and the rule were committed before
any run: 20 knots evenly in z; 20 evenly in asinh z; 20 at quantiles of the quoted z; 15 evenly
in asinh z. On each side of 0 the intervals are shared in proportion to that side's length on
the spacing's scale (for quantiles, its share of quotes). The rule: the per-snapshot mean
distance over all held-out designs, on the candidates' common support, averaged over each
development set, then over the two sets.

| candidate | crypto development (26) | SPX development, every third day (41) | average |
|:--|--:|--:|--:|
| **15 knots, asinh** | 1.960 | 0.225 | **1.092** |
| 20 knots, quantiles | 1.971 | 0.217 | 1.094 |
| 20 knots, asinh | 1.960 | 0.235 | 1.098 |
| 20 knots, even | 1.953 | 0.353 | 1.153 |

15 knots evenly in asinh z became the default; on BTC alone the order is the same (1.144, 1.147,
1.151, 1.207). Its margin over quantile knots is small. Even spacing loses on SPX: 20 knots over
z ∈ [−27, 5] leave one knot within |z| < 1.7. On crypto, whose quotes lie within |z| ≲ 8, the
four are within 0.02 of each other.

On the same development days, against the default (CVI minus smileforge, per-snapshot means,
95% weekly-block intervals):

| | all | strike blocks | wings | expiries |
|---|---|---|---|---|
| SPX development (41 days), CVI | +0.072 [+0.055, +0.089] | +0.001 [+0.001, +0.001] | +0.485 [+0.332, +0.640] | +0.042 [+0.033, +0.052] |
| SPX development (41 days), CVI-repo | +0.803 [+0.606, +1.004] | +0.630 [+0.454, +0.811] | +2.143 [+1.793, +2.482] | +0.651 [+0.466, +0.842] |
| crypto development (26), CVI | +1.676 [+1.504, +1.852] | +0.120 [+0.078, +0.159] | +0.218 [+0.084, +0.384] | +4.04 [+3.65, +4.43] |
| crypto development (26), CVI-repo | +1.649 [+1.486, +1.817] | +0.080 [+0.031, +0.126] | +0.145 [+0.047, +0.257] | +4.04 [+3.66, +4.43] |

On SPX the knot range was most of CVI's gap: on |z| ≤ 6 the gap falls from +0.319 to +0.070, and
beyond, where the previous CVI priced at the edge knot's variance, from +3.89 to +0.115. On crypto
development, CVI-repo was slightly better on strike blocks and wings, and both trail the default
by about the same amount.

**On the test sets**, run once with the chosen placement (§6): CVI minus smileforge is +0.049
[+0.042, +0.058] half-spreads on SPX 2025 (+1.047 under the previous rules), +0.054 [+0.048,
+0.061] on |z| ≤ 6 (+0.377 [+0.343, +0.409]) and +0.032 [+0.002, +0.066] beyond (+4.67). On
crypto it is unchanged overall (+1.249) and closer on wings (+0.082 against +0.112), and on
synthetic markets the truth error over all designs moves from 238 to 234 bp (smileforge 148).
Audit flags shrink in size everywhere (worst convexity residual 4×10⁻⁵ against 0.029 on SPX
2025) and in number on crypto (121 of 368 surfaces against 368) and synthetic markets (12 of 60
against 45). Single-core fits are slightly faster than before (447 against 537 ms on crypto,
6.7 against 8.9 s on SPX 2025; see Speed).

**Where the audit flags sit** (rx `20261223-113949-cvi-diag-d9cc`: the full fit of every SPX
2025 and BTC test day and of every synthetic market refitted, every violation located, and the
audit fixed as in † of §6, so that all 126 SPX surfaces are audited):

- **Between the check points, inside the knots.** The solver's check points are evenly spaced
  in z between the edge knots: on the median SPX surface, whose knots span z ∈ [−24, 4.7], the 50
  butterfly points are 0.57 apart and the 20 calendar points 1.5 apart (0.24 and 0.65 on BTC,
  knots over [−6.6, 5.6]). At the expiries, every convexity violation lies inside the knots
  (2,199 grid points on 85 SPX surfaces, 164 on 33 BTC surfaces, 20 on 4 synthetic ones),
  between two check points and away from the money: |z| ≥ 2.4 on SPX (median 3.8, 99% on the
  call side) and |z| ≥ 3.9 on BTC (median 6.4, 87% on the put side); 85% and 73% of them are at
  strikes beyond the quotes of their own expiry, which the knots cover because they span the
  quotes of all expiries. The largest calendar violation of a surface lies inside the knots of
  both expiries on 124 of 126 SPX surfaces and on 50 of the 73 flagged BTC ones, and beyond the
  edge knot of the shorter expiry on the others.
- **Beyond the edge knots.** No convexity check fails there, although more than half of the
  audit grid lies beyond the knots on the median surface. The variance is affine in k there,
  so the certificate's wing conditions (obligation 3 in [`certificate.md`](certificate.md)) apply
  exactly: on all 17,466 wings of the two test sets the slope is below 2 and q₁ ≥ 0, so a wing
  is sound if and only if q₀ ≥ 0, the density condition at the edge knot, which CVI imposes in
  linearized form. It holds on every BTC wing
  (g ≥ −2×10⁻¹² at the knot) and fails on 169 of 13,914 SPX wings (1.2%), all on the call side
  and all on the 92 surfaces whose passes had not converged, by at most 1.4×10⁻⁴ in g: the
  density is negative over at most 0.002 in z beyond the knot, with a mass of at most 3×10⁻¹⁰,
  below what the audit resolves.
- **More passes.** With a cap of 50 passes instead of 5, on every BTC test day and every sixth
  SPX test day (21): 145 of 184 BTC fits and all 21 SPX fits meet the convergence test (median
  7 and 6 passes, at most 27 on SPX); the same 93 BTC surfaces and all 21 SPX surfaces are
  flagged, with the same worst residuals; the edge-knot defects of the SPX wings vanish
  (g ≥ −4×10⁻¹³; 16 wings on 7 of these surfaces had them with 5 passes).

## 8. Recommendation and the cost of the certificate

- Use `fit`'s defaults: the coverage grid, the roughness prior, gap-scaled term smoothing and four
  inserted slices per gap. `slices=0` is the fast path when only the listed expiries matter
  (10 ms against 34 ms on crypto, identical at those expiries). Between expiries it is no better
  than CVI, so it should not be used there.
- Certifying the fitted slices takes 5–6 ms per crypto or synthetic fit and about 40 ms for
  52–56 SPX expiries; certifying the whole published surface, inserted slices included, takes
  about five times as long and most of the refined fit (see Speed). A
  floating-point pre-screen would only speed up rejections, which the fit rarely produces. What
  pays is not proving a slice or pair twice: proofs are cached on the exact stored numbers, so the
  fitted slices inside a refined surface, and the re-checks of a gap whose slices were repaired,
  cost a lookup.
- It has not cost held-out accuracy in these data. The conservative time interpolation did, and
  refinement recovers most of that.
- What the certificate buys is a guarantee no comparator offers here:
  - CVI's finite-grid constraints left small violations (convexity or calendar order, at most
    9×10⁻⁶ on crypto and 9×10⁻⁵ on SPX 2025) on 121 of 368 crypto test surfaces and on all 126
    SPX 2025 test surfaces;
  - the spline and SVI violate static arbitrage on nearly every fit.
- Open: expiries under a week, the default's weakest SPX class (0.67 half-spreads, still ahead of
  CVI's 0.76), and the SPX 2026 fit time (838 ms, of which 466 ms without inserted slices).

## 9. Limitations

- **SPX 2026** is three snapshots of one day of delayed, unsynchronized quotes. Knots at ±0.5 were
  adopted after SPX 2026 fits failed (§8a), so it is not an independent test of them; SPX 2025
  is.
- **SPX 2025** uses end-of-day quotes of one vendor; the test covers the second half of one year.
  Its development days chose the term scale and revealed the one-sided start (§8b).
- **Term scale on crypto.** The held-out crypto test prefers the previous term scale by 0.004
  half-spreads (0.015 on wings); the default was chosen before and not revised.
- **Crypto** comes from cached 5-minute quotes; snapshots are synchronized only up to that
  resolution.
- **Timing** ran on one pinned core of a shared Threadripper 2990WX workstation under the
  schedutil governor. Models were interleaved to share any drift. The comparators' timings come
  from an earlier run on the same machine and core, those of SSVI and the spline on SPX 2025
  chains and those of CVI as in its paper from later ones. The accuracy runs' fit times (12–16
  parallel workers) are not comparable to these.
- **CVI** runs through an independent implementation of its paper, with the paper's rules where
  they differ (§8c), and its knot placement chosen among four candidates on the development sets.
  Its knots end at the outermost quotes, the narrowest range the paper allows; a range reaching
  beyond them, which the paper also allows, was not among the candidates. λ stayed at the
  paper's 0.05 (under the previous rules, λ ∈ {0.01, 0.05, 0.2} and 12 or 20 knots changed results
  by ≤ 0.03 half-spreads in the first benchmark). The discretized constraints are the
  implementation's (50 butterfly points, 20 calendar points, evenly in z between the edge
  knots), denser than the paper's 20 strikes but sparse when the knots span z ∈ [−36, 6]; its
  remaining audit flags lie between these points (§8c).

## Reproduce

Environment: `uv sync --locked --python 3.12` (the runs above used Python 3.12.11, NumPy 2.3.5,
SciPy 1.17.0 and the pinned comparators; see
[`src/experiments/README.md`](../src/experiments/README.md)). From the repository root, with the
snapshots listed in `data/manifest.csv` under `data/snapshots/`, and BLAS limited to one thread:

```sh
bench() { uv run python -m experiments.benchmark "$@"; }
bench controls && bench calendar
for d in crypto-dev crypto-test spx synthetic; do
  bench run $d --models smileforge,smileforge-r0,CVI,SVI,SSVI,Spline --name $d-default --workers 12
done
bench run spx-test --models smileforge,CVI --name spx-test-default --workers 16
# SSVI and the spline on the SPX 2025 test: rx 20261223-081937-spx25-comparators-5b67; their
# paired comparisons (§6): rx 20261223-095449-spx25-comparators-analysis-ac37
bench run spx-test --models SSVI,Spline --name spx-test-comparators --workers 16
# one-at-a-time changes around the default (the §8b table moved around 0.5)
bench run spx-dev --models sweep --name spx-dev-sweep --workers 16
bench run crypto-dev --models sweep --name crypto-dev-sweep --workers 16
bench run spx-dev3 --models smileforge,CVI --name spx-dev3 --workers 16   # 41 of the 52 days
# CVI's knot placement (§8c): the four candidates on the development sets
bench run crypto-dev --models cvi-knots --name cvip-dev-crypto --workers 16
bench run spx-dev3 --models cvi-knots --name cvip-dev-spx --workers 16
bench run crypto-dev --models tuning --name crypto-dev-tuning   # the first benchmark's tuning (§2)
taskset -c 2 uv run python -m experiments.benchmark timing --reps 15
bench report
```
