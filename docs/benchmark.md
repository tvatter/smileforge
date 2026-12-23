# Certified volatility-surface fitting: benchmark note

*Status: working note for a later paper. All numbers come from `python -m experiments.benchmark report`,
which writes the full tables and per-snapshot CSVs to `data/results/report/` (not tracked).
Data snapshots are listed with their SHA-256 in [`../data/manifest.csv`](../data/manifest.csv).*

## Decision in brief

- **The method (December 2026).** `fit`'s defaults are the configuration chosen in §8a:
  - the coverage grid built from the quotes: knots at 0 and ±0.5, then doubling out to the most
    extreme quoted z of any expiry;
  - a prior on the roughness $\int f''^2$ of each smile (sd 3), over a weak prior on the shape
    parameters (sd 3);
  - term smoothing that grows with the square root of the gap between expiries (0.5 per
    square-root year, about 0.15 over a month);
  - four certified slices inserted per gap, repaired when they fail.

  The benchmark labels it `smileforge`, and `smileforge-r0` is the same fit without inserted
  slices. The draft method of the first benchmark (fixed G5, G7, G8 or W10 grid, shape prior
  sd 0.5, no roughness prior, flat term smoothing) is kept as the `legacy` models. All results
  below come from one rerun of every model on every dataset with the same code (§6).
- **Accuracy.** smileforge is closer to the quotes than CVI on every dataset and every held-out
  design. Paired per-snapshot differences, smileforge minus CVI, in half-spreads with 95%
  weekly-block-bootstrap intervals:

  | | strike blocks | wings | expiries |
  |---|---|---|---|
  | crypto test (368 snapshots) | −0.049 [−0.057, −0.041] | −0.127 [−0.150, −0.103] | −3.03 [−3.20, −2.87] |
  | crypto development (26 snapshots) | −0.082 [−0.127, −0.035] | −0.151 [−0.260, −0.052] | −4.04 [−4.43, −3.66] |
  | SPX (3 snapshots of one day) | −1.61 | −4.09 | −1.44 |

  On synthetic markets the truth error falls by 19 bp on strike blocks, 27 bp on wings and
  135 bp on expiries, with snapshot-bootstrap intervals that exclude zero. The crypto test dates
  were used only for confirmation, never for a choice, and agree with the development dates on
  every design. smileforge is also ahead of the unconstrained spline on crypto test quotes
  (0.14 [0.09, 0.18] half-spreads on common support).
- **Arbitrage.** No smileforge fit failed or was flagged by the independent audit: 457 audited
  surfaces (60 synthetic, 26 + 368 crypto, 3 SPX) and every held-out fit certified. CVI is
  flagged on every crypto and SPX surface, and the spline on every audited surface.
- **Speed** (one core of an AMD Threadripper 2990WX, median fit from observations to a certified
  surface): 35 ms on crypto, 36 ms on synthetic markets and 1.2 s on a full SPX chain of 54
  expiries, against 537 ms, 592 ms and 9.1 s for CVI. That is 15×, 16× and 8× faster, or 51×,
  55× and 12× without inserted slices.
- **What it costs.**
  - Knots at ±0.5 were needed for every SPX fit to certify (§8a). On crypto they cost
    +0.018 half-spreads on development strike blocks ([+0.003, +0.036]), from deep-put
    extrapolation; on the test dates strike blocks went from 0.066 (knots at ±1) to 0.072.
    smileforge stays ahead of CVI there.
  - On the replay fixture the coverage grid's held-out error is higher than G8's (pooled MAE
    0.283 → 0.308, max 1.66 → 3.16 errors).
  - On synthetic outliers the draft method is better (102 bp against 123 on strike blocks and
    wings), as is SSVI (95).
  - On SPX, fits take 7× longer than with the draft's fixed G8 grid (1.2 s against 166 ms), and
    174 of 1,911 gaps (9%) keep no inserted slice and fall back to the plain blend of calls,
    which is arbitrage-free but loses the refinement's accuracy between those expiries.
- **Where simpler models win.**
  - SSVI on surfaces of its own family: 27–29 bp truth RMSE on the smooth and skew SSVI truths,
    against 44–79 bp for smileforge, and slightly on synthetic expiry holdouts (−4 bp,
    [−10, −1]). It is correctly specified there.
  - CVI on clean synthetic smiles: 31 bp against 34 in the base mode, 25 against 28 with a
    missing call wing.
  - The unconstrained spline is the fastest fit (4 ms on crypto), but it violates static
    arbitrage on every fit and prices 93% of the crypto test targets.

## 1. What was compared

| Model | Implementation | Guarantee | Time interpolation |
|---|---|---|---|
| smileforge | this repository, `fit` defaults: coverage grid (h = 0.5), roughness prior (sd 3), term smoothing (0.5 per square-root year), 4 inserted slices per gap, repaired when they fail | **continuous certificate**: exact rational check of every slice (positivity, density on each cubic cell, both affine wings) and of adjacent pairs (merged-partition gaps, tail-slope order), inserted slices included | normalized calls at fixed K/F, exact ATM-variance weight (after Gatheral–Jacquier Lemma 5.1), between inserted slices |
| smileforge-r0 | as above, `slices=0` | same certificate | as above, between fitted expiries |
| smileforge-G5/G7/G8/W10 (± `-smooth`, ± `-r4`) | the draft method (`legacy`): fixed grid, shape prior sd 0.5, no roughness prior; `-smooth` adds term smoothing of 0.15 per gap whatever its length; `-r4` inserts 4 slices per gap as above | same certificate | as above |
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
- **Metrics.** The main metric is distance outside the bid–ask spread,
  max(B − P̂, 0, P̂ − A) / max((A − B)/2, ε), with ε equal to half a tick in premium units:
  - SPX: 0.05/0.10 USD ticks;
  - Deribit: 0.0001/0.0005 coin ticks.

  Also reported: share inside the spread, IV error in bp, coverage, reliability counts, and
  common-support figures (targets every model prices).
- **Tuning.** In the first benchmark each comparator family had an equal budget of four
  configurations, selected on the crypto development dates and frozen in
  [`frozen.json`](../src/experiments/benchmark/configs/frozen.json) before scoring the test dates.
  The tuned choices changed test results by ≤ 0.03 half-spreads, so defaults are reported. The
  method itself was chosen on the development dates and synthetic markets (§8a); the test dates
  were scored only in confirmation runs.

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

All accuracy results come from one run of every model on every dataset with the code of this
branch (rx `20261223-005248-final-accuracy-1254`, 12 worker processes with one BLAS thread each).
Timings come from a separate single-process run (Speed, below). The tables pool all held-out
targets; the paired differences average per snapshot first, so the two differ slightly.

![held-out error against fit latency](figures/error_vs_latency.png)

*Latency is the single-core median from the timing run (interleaved, 15 repetitions); bars run to
p95. Error is the held-out mean over all splits: truth RMSE for synthetic data, distance outside
the spread for markets.*

**Crypto test dates** (368 snapshots, 232k held-out targets per model). Columns:
- coverage: share of targets the model prices;
- inside: share inside the spread over all targets, with unpriced targets counted as outside;
- mean distance and IV MAD: on common support (targets every model prices);
- by split: mean distance per held-out design, over all priced targets.

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **smileforge** | 1.00 | 0.78 | 0.28 | 0.07 | 0.21 | 0.55 | 25.8 |
| smileforge-r0 | 1.00 | 0.61 | 1.57 | 0.07 | 0.21 | 3.56 | 41.7 |
| smileforge-G8-smooth-r4 (draft) | 1.00 | 0.70 | 0.39 | 0.24 | 0.52 | 0.59 | 31.9 |
| smileforge-W10-smooth-r4 (draft) | 1.00 | 0.73 | 0.36 | 0.20 | 0.61 | 0.56 | 26.9 |
| smileforge-G7-smooth (draft) | 1.00 | 0.59 | 1.60 | 0.17 | 0.40 | 3.49 | 47.1 |
| smileforge-G5 (draft) | 1.00 | 0.34 | 2.05 | 0.96 | 1.32 | 3.44 | 110.3 |
| CVI | 1.00 | 0.60 | 1.59 | 0.12 | 0.33 | 3.52 | 45.6 |
| SVI | 1.00 | 0.69 | 1.58 | 0.67 | 1.92 | 3.06 | 33.2 |
| SSVI | 1.00 | 0.36 | 1.16 | 1.02 | 1.34 | 1.26 | 90.2 |
| Spline | 0.93 | 0.67 | 0.42 | 0.12 | 0.45 | 0.76 | 30.9 |

Paired per-snapshot differences against smileforge, on common support, with 95% intervals from a
weekly block bootstrap (positive favors smileforge):
- CVI: +1.34 [+1.27, +1.41] overall; +0.04 [+0.04, +0.05] on strike blocks, +0.20 [+0.17, +0.22]
  on wings, +3.04 [+2.88, +3.21] on expiries.
- Spline: +0.14 [+0.09, +0.18] overall. It is level with smileforge only for 30–90 days
  (−0.12 [−0.25, 0.00]).
- The draft G8-smooth-r4: +0.11 [+0.10, +0.13] overall, +0.38 on wings.
- smileforge-r0: +3.08 on expiries, 0 elsewhere. Without inserted slices, expiry holdouts are
  slightly worse than CVI's (+0.040 [+0.029, +0.052], per snapshot over all targets).

**Crypto development dates** (26 snapshots; strike blocks / wings / expiries): smileforge
0.13 / 0.23 / 0.49, CVI 0.21 / 0.41 / 4.54, spline 0.11 / 0.36 / 0.69, SSVI 1.42 / 1.72 / 1.52.
The spline's edge on development strike blocks comes from the 9% of targets it does not price; on
common support smileforge is ahead by 0.05 [0.02, 0.07].

The full stratified tables are in `data/results/report/RESULTS.md` after running the report.

**SPX, 21 Dec 2026** (3 snapshots, 76k held-out targets per model; same columns):

| model | coverage | inside | mean distance | strike blocks | wings | expiries | IV MAD bp |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **smileforge** | 1.00 | 0.71 | 1.17 | 0.31 | 0.98 | 2.18 | 3.2 |
| smileforge-r0 | 1.00 | 0.69 | 1.21 | 0.31 | 0.98 | 2.24 | 3.4 |
| smileforge-G8-smooth-r4 (draft) | 1.00 | 0.36 | 2.39 | 1.37 | 4.60 | 3.00 | 9.5 |
| smileforge-W10-smooth-r4 (draft) | 1.00 | 0.58 | 1.40 | 0.47 | 2.22 | 2.29 | 4.3 |
| smileforge-G7-smooth (draft) | 1.00 | 0.29 | 2.90 | 1.79 | 5.95 | 3.47 | 11.9 |
| smileforge-G5 (draft) | 1.00 | 0.08 | 6.40 | 5.33 | 11.31 | 6.38 | 29.0 |
| CVI | 1.00 | 0.49 | 2.94 | 1.92 | 5.07 | 3.61 | 5.6 |
| SVI | 1.00 | 0.17 | 5.00 | 2.81 | 15.72 | 6.35 | 18.6 |
| SSVI | 1.00 | 0.06 | 9.51 | 8.64 | 13.99 | 9.42 | 47.7 |
| Spline | 0.97 | 0.41 | 3.41 | 0.80 | 1.99 | 6.43 | 8.8 |

smileforge is best on each of the three snapshots and each design; with three snapshots of one
day, no interval is given. The hand-chosen W10 grid of the first benchmark, picked after seeing
this day, is beaten by the coverage grid, which reads the knot range off the quotes.

**Synthetic** (60 markets; truth IV RMSE in bp, by held-out design):

| model | expiries | strike blocks | wings | inside |
|:--|--:|--:|--:|--:|
| **smileforge** | 221 | 60 | 103 | 0.89 |
| smileforge-r0 | 346 | 60 | 103 | 0.71 |
| smileforge-G8-smooth-r4 (draft) | 216 | 56 | 110 | 0.88 |
| smileforge-W10-smooth-r4 (draft) | 217 | 79 | 168 | 0.84 |
| smileforge-G5 (draft) | 355 | 79 | 126 | 0.64 |
| CVI | 350 | 98 | 163 | 0.68 |
| SVI | 1821 | 253 | 218 | 0.78 |
| SSVI | 217 | 75 | 118 | 0.86 |
| Spline | 384 | 146 | 300 | 0.70 |

The interior-expiry RMSE is dominated by the event truth: no time interpolation can recover a jump
between two listed expiries. On strike blocks and wings together:
- by mode (smileforge / CVI / SSVI / draft G8-smooth-r4): base 34 / 31 / 83 / 50, missing call
  wing 28 / 25 / 75 / 50, sparse wings 32 / 34 / 82 / 58, outliers 123 / 211 / 95 / 102. CVI is
  best on clean smiles; SSVI and the draft hold outliers better;
- by truth family: SSVI is best on its own families (smooth 27 bp, skew 29, against 79 and 44 for
  smileforge), where it is correctly specified. On the event family the draft is best (67 bp),
  then smileforge (82), CVI (118) and SSVI (144).

**Reliability and guarantee scope** (all attempted fits; audit = full fits flagged on bounds,
slope, convexity or calendar on the common grid, tolerance 10⁻¹⁰):

| | synthetic fits / failed / audit-flagged | crypto test | SPX | worst audit violation (crypto test) |
|---|---|---|---|---|
| smileforge, smileforge-r0 | 780 / 0 / 0 of 60 | 4784 / 0 / 0 of 368 | 39 / 0 / 0 of 3 | 5×10⁻¹³ (rounding) |
| draft smileforge models | 780 / 0–1 / 0 of 60 | 4784 / 0 / 0 of 368 | 39 / 0 / 0 of 3 | 5×10⁻¹³ |
| CVI | 780 / 3 / 45 of 60 | 4784 / 0 / 368 of 368 | 39 / 0 / 3 of 3 | convexity 0.013 |
| SVI | 780 / 0 / 41 of 60 | 4784 / 0 / 362 of 368 | 39 / 0 / 3 of 3 | convexity 1.1, calendar 0.95 |
| SSVI | 780 / 0 / 0 of 60 | 4784 / 0 / 0 of 368 | 39 / 0 / 0 of 3 | rounding |
| Spline | 780 / 0 / 60 of 60 | 4784 / 0 / 368 of 368 | 39 / 0 / 3 of 3 | convexity 8.0 |

Further reliability notes:
- The one failed draft fit is smileforge-W10 without smoothing on a synthetic market: the
  certificate rejected it and no surface was published.
- On the development dates, too, no smileforge fit failed or was flagged (338 fits, 26 audited);
  CVI was flagged on all 26 and SVI on 24.
- CVI hit its default 5-iteration cap without meeting its 10⁻⁶ convergence test on 4,696 of 4,784
  crypto test fits and on all 39 SPX fits; its solver status was always optimal.
- SVI reported solver flags on 29 crypto test fits, 358 of 780 synthetic fits and 28 of 39 SPX
  fits.
- The spline leaves 3–9% of targets unpriced, outside its fitted domain; they count as failures
  in "inside".
- No failed fit was ever replaced by a previous surface.
- **Inserted slices.** smileforge repairs an inserted slice that fails; a gap whose slices still
  fail keeps none and falls back to the plain blend of calls, which is arbitrage-free:

  | | gaps | repaired | kept no slice |
  |---|--:|--:|--:|
  | crypto development | 2,282 | 40 (1.8%) | 0 |
  | crypto test | 38,576 | 412 (1.1%) | 16 (0.04%) |
  | SPX | 1,911 | 626 (33%) | 174 (9.1%) |
  | synthetic | 7,980 | 30 (0.4%) | 15 (0.2%) |

  Every gap that kept no slice failed on calendar order, except five synthetic gaps that failed
  on butterfly. With the draft method and no term smoothing (G8-r4), 1,659 crypto test gaps kept
  no slice; term smoothing (G8-smooth-r4) brought that to 0.

**Speed** (rx `20261223-013504-final-timing-407e`: one process pinned to one core of an AMD
Ryzen Threadripper 2990WX workstation, schedutil governor, Python 3.12.11, NumPy 2.3.5, SciPy
1.17.0, one BLAS thread, no other run of ours on the machine; median ms over 15 interleaved
repetitions, p90 in parentheses, from observations to a usable surface; inputs: three crypto
snapshots, three synthetic markets and the first SPX snapshot, 54 expiries):

| model | crypto | synthetic | SPX |
|:--|--:|--:|--:|
| **smileforge** | 35 (39) | 36 (37) | 1,156 (1,236) |
| smileforge-r0 | 10.5 (11.5) | 10.7 (11.9) | 737 (771) |
| smileforge-G8-smooth-r4 (draft) | 26 (27) | 30 (31) | 166 (177) |
| CVI | 537 (577) | 592 (714) | 9,120 (9,682) |
| SVI | 1,654 (1,815) | 432 (6,851) | 55,273 (56,790) |
| SSVI | 49 (50) | 65 (151) | 2,348 (2,523) |
| Spline | 4.2 (4.5) | 5.6 (5.8) | 541 (570) |

smileforge is 15×, 16× and 8× faster than CVI; without inserted slices, 51×, 55× and 12×. On SPX
it is 7× slower than the draft method. Most of that is the fit itself (737 ms without slices, on
about 13 knots against 8, with near-money cells that need repair), not the inserted slices.

Other timing results:
- **Certificate.** 5–6 ms on crypto and synthetic fits: 14–17% of the refined fit, about half of
  the unrefined one. On SPX, 43 ms: 4% of the refined fit, 6% of the unrefined one.
- **Queries.** 10,000 strikes cost 1.8 ms at an expiry and 8.2 ms between expiries for
  smileforge, where each price is inverted from blended calls; 0.6–5.9 ms for the native
  SSVI/SVI/spline models; 38 ms for CVI with the benchmark blend.
- **External audit.** Timed separately, at 6–70 ms.
- **First call** in a fresh process: about 530 ms for imports and preparation, after which
  smileforge's first fit takes 40–43 ms (14 ms without inserted slices).
- **Sequential updates and warm starts**, over 12 successive synthetic markets:

  | variant | ms per update | Newton steps | truth RMSE (bp) |
  |---|---|---|---|
  | cold start | 37.8 | 5 | 11.9 |
  | numerical start only | 37.5 | 4.1 | 11.9 |
  | prior center only | 37.5 | 5 | 12.1 |
  | both (`previous`) | 37.1 | 4.2 | 12.1 |

  Warm starts save about one Newton step, which the inserted slices dwarf. Centring the prior on
  the previous surface is a statistical choice; it slightly hurt here on independent draws. No
  speed-up is claimed.
- **Speed-ups of this branch** against `main` before it (032ba3d), on the same computations (the
  draft objective on G8 and W10 with identical parameters, outputs equal), same machine and core,
  median of three runs:

  | | main (ms) | branch (ms) | speed-up |
  |---|--:|--:|--:|
  | synthetic fit | 8.7 | 8.2 | 1.06× |
  | synthetic fit + 4 inserted slices | 34.0 | 28.8 | 1.18× |
  | prices between expiries, 10,000 strikes | 32.9 | 7.4 | 4.4× |
  | SPX fit, G8 | 84.4 | 68.7 | 1.23× |
  | SPX fit + 4 inserted slices, W10 | 496 | 255 | 1.95× |

  Certificates are 1.06–1.10× faster; a BTC fit 1.01× (1.17× with inserted slices); an SPX G8 fit
  with inserted slices 1.26×. The SPX W10 row is not the same work: this branch also repairs the
  two gaps that `main` left on the blend. Prices at an expiry are unchanged (1.25 ms).

## 7. Why each approach wins where it does

- **Between expiries.** Blending normalized calls of two expiries with one weight for all strikes
  is arbitrage-free. But in the wings the blended price is dominated by the later expiry's. Held-out
  interior expiries were therefore biased upward by 100–500 bp in the wings, for smileforge and for
  CVI under the same blend, even on smooth SSVI truth.
  - Certified refinement interpolates ATM total variance and shape in time and certifies the new
    slices. A minimal, center-weighted correction keeps wing slopes ordered; without it about half
    the gaps fail tail order.
  - With refinement, crypto test expiry holdouts fall from 3.56 (smileforge-r0) to 0.55
    half-spreads, against 0.76 for the spline and 3.52 for CVI.
  - More slices per gap help steadily. This was measured in the first benchmark, on the draft
    method (`--models slices`, G8 with term smoothing, crypto test dates, the earlier expiry
    design; fit plus refinement time on a cluster node, not the timing protocol):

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
  should be, and poor otherwise: 9.5 half-spreads on SPX, and a 269 bp floor on the event smile.
- **Knot range.** Among the fixed grids of the draft, G5 is too stiff everywhere, and G7 against G8
  depends on the market: G7 is better on crypto, G8 on SPX. SPX puts extend to z ≈ −26 ATM
  standard deviations, past G8's last knot at −3.5; a knot at −6 (W10) halves the SPX wing error.
  The coverage grid reads the range off the quotes instead, and beats W10 on SPX wings (0.98
  against 2.22 half-spreads) without being chosen on that day.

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

**Confirmation** (the final run of §6, method frozen; per-snapshot means, strike blocks / wings /
expiries, half-spreads):

- crypto test: 0.072 / 0.208 / 0.567, against CVI 0.122 / 0.335 / 3.60. A
  confirmation with knots at ±1, run before the change, gave 0.066 / 0.210 / 0.562.
- crypto development: 0.133 / 0.232 / 0.483, against CVI 0.215 / 0.383 / 4.53. The test dates
  agree with the development dates on every design.
- SPX: 39 of 39 fits certified; 0.31 / 0.98 / 2.18, against 0.47 / 2.22 / 2.29 for the draft on
  W10 and 1.92 / 5.07 / 3.61 for CVI.
- Synthetic, pooled truth RMSE in bp: 60 / 103 / 221, against CVI 98 / 163 / 350.

## 8. Recommendation and the cost of the certificate

- Use `fit`'s defaults: the coverage grid, the roughness prior, gap-scaled term smoothing and four
  inserted slices per gap. `slices=0` is the fast path when only the listed expiries matter
  (10.5 ms against 35 ms on crypto, identical at those expiries). Between expiries it is no better
  than CVI, so it should not be used there.
- The certificate takes 5–6 ms per crypto or synthetic fit: 14–17% of the refined fit and about
  half of the unrefined one. On SPX it takes 43 ms, 4% of the fit. A floating-point pre-screen
  would only speed up rejections, which the fit rarely produces. What pays is not proving a slice
  or pair twice: proofs are cached on the exact stored numbers, so the fitted slices inside a
  refined surface, and the re-checks of a gap whose slices were repaired, cost a lookup.
- It has not cost held-out accuracy in these data. The conservative time interpolation did, and
  refinement recovers most of that.
- What the certificate buys is a guarantee no comparator offers here:
  - CVI's finite-grid constraints left convexity violations on every crypto test surface;
  - the spline and SVI violate static arbitrage on nearly every fit.
- Open: the SPX fit time. Most of the 1.2 s is the fit and its repair on about 13 knots
  (737 ms without inserted slices), so that is where to look next.

## 9. Limitations

- **SPX** is three snapshots of one day of delayed, unsynchronized quotes. Knots at ±0.5 and the
  gap-scaled term smoothing were adopted after SPX fits failed (§8a), so SPX is not an
  independent test of them; new SPX dates are.
- **Crypto** comes from cached 5-minute quotes; snapshots are synchronized only up to that
  resolution.
- **Timing** ran on one pinned core of a shared Threadripper 2990WX workstation under the
  schedutil governor. Models were interleaved to share any drift. The accuracy run's fit times
  (12 parallel workers) are not comparable to these.
- **CVI** ran at library defaults. Its tuned variants (λ ∈ {0.01, 0.05, 0.2}, 12 or 20 knots) were
  scored in the first benchmark and changed its results by ≤ 0.03 half-spreads; they were not
  rerun.

## Reproduce

Environment: `uv sync --locked --python 3.12` (the runs above used Python 3.12.11, NumPy 2.3.5,
SciPy 1.17.0 and the pinned comparators; see
[`src/experiments/README.md`](../src/experiments/README.md)). From the repository root, with the
snapshots listed in `data/manifest.csv` under `data/snapshots/`, and BLAS limited to one thread:

```sh
bench() { uv run python -m experiments.benchmark "$@"; }
bench controls && bench calendar
for d in crypto-dev crypto-test spx synthetic; do
  bench run $d --models all --name $d-default --workers 12   # the method, the draft, comparators
done
bench run crypto-dev --models tuning --name crypto-dev-tuning   # the first benchmark's tuning
taskset -c 2 uv run python -m experiments.benchmark timing --reps 15
bench report
```
