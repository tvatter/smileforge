# Why LSCW is close enough to arbitrage-free for a small repair: the plan

Branch `exp/why-lscw`, not to be merged. Development data only: synthetic (60
markets), btc-dev (13 days), spx-dev (every fourth trading day of January to
June 2025, 31 days; the main arms on all 121).

## What had been seen when this was written

This plan was written before the sweeps, but not before any result. While the
code was being written, some arms were run on three snapshots and their
outcomes were read:

- SPX of index 31 of spx-dev (not among the 31 days of the sweep, but among
  the 121): `lscw`, four plain or raw variants, CVI, CVI without constraints
  and the tensor P-spline;
- BTC of 12 February 2025 and the synthetic market event/outliers/0 (both in
  the sweeps): about every fifth and every seventh arm.

There, plain splines ran off where there are no quotes; CVI without its
constraints was repaired in seven steps; and several repairs that failed as
shipped succeeded without the damping. The undamped repair, the 60-step budget
and predictions 3 and 7 below owe something to these trials. The arms, the
measures and the threshold of "works" were fixed after them.

## The claim

LSCW as fitted is not free of arbitrage: on SPX almost no surface certifies.
"Works" means: the repair as shipped (at most ten steps, each damped so that a
shape parameter moves by at most 0.7 and a log level by at most 0.2) gives
slices that certify, and moves them by less than a half-spread at 95% of the
quotes.

## Arms (`arms.py`)

One fitter (`engine.py`) with LSCW's objective and a switch per ingredient; it
reproduces `fit_lscw` and `repair` to 1e-10 (`check.py`, three snapshots).
Unless stated, fits run to convergence and use expiries with five quotes or
more, so that a spline fitted per expiry is defined; `lscw-default` is the
shipped fit.

1. Removals, from LSCW: the coupling (`-term`), the roughness (`-rough`), the
   shape prior (`-shape`), the level prior, the Huber loss, the error weights;
   every subset of {coupling, roughness, shape prior}, the last being `bare`;
   `bare-6steps`, the same stopped after the shipped six damped steps, as the
   damping is itself a regularization; `bare-ls`, also without the Huber loss.
   Other knots (h = 0.25, h = 1, every cell halved, 16 even, 16 even in
   asinh z), with and without coupling. Other normalizations: a data level
   per expiry, sigma_0 sqrt T with one sigma_0, one level for all (knots fixed
   in k), with and without coupling. Free ends (B-splines). Priors independent
   in the knot values rather than in LSCW's parameters. Sweeps of the three
   scales.
2. Factorial, from a plain spline: a natural spline per expiry, least squares
   with GCV smoothing, 16 even knots in k, and all 32 combinations of
   {normalization, doubling knots, dimensionless roughness of sd 3, coupling,
   Huber loss}.
3. P-splines as in the earlier trial (B-splines, second differences, GCV).
4. CVI, CVI without any of its constraints, and fast-vollib's tensor P-spline
   (reimplemented; checked against the package on two snapshots).

Repairs: the fit's own (Hessian, coupled, levels free for LSCW and held where
they are data), undamped, the Hessian's diagonal blocks only, the
center-weighted norm; on LSCW also a diagonal metric, the ATM variance held,
and the level held with f(0) free.

## Measures

Per surface and arm: whether it certifies as fitted; slices with g < 0 and
pairs out of calendar order, inside the quotes, between the last quote and
the end knot, and in the wings; the worst butterfly and inversion against the
cost of trading them; nonpositive variances, slopes below 0 or above 2.
Per repair: certified within ten steps, certified within 60 (20 s at most),
steps, the largest damping factor; the move at the quotes in half-spreads
(mean, 95%, max), at the end knots in relative volatility, and in the
objective; the gaps left on the plain blend after `insert`; time (indicative:
runs share the machine).
Held out (strike blocks, wings, expiries), for the arms of `HELD_OUT`: mean
distance outside the spread, as fitted, repaired and published.

## Predictions to be tested

1. Normalization: without it, one set of knots cannot resolve a two-day and a
   two-year smile. Doubling knots may make up for it, being scale-free.
2. Coupling: reduces calendar violations; not needed for repairability.
3. Roughness: decisive in cells without quotes (informed by the trials).
4. Knots: few knots are enough; dense knots are harmless once the roughness is
   penalized.
5. Basis: irrelevant by itself; exactly so in the fit and in an undamped
   repair.
6. Huber and weights: secondary.
7. Repair: the metric matters for the size of the move, not for success; free
   levels hardly matter; the damping can decide success (informed by the
   trials).

Any arm added later is marked as such in the summary.

## Deviations

- Added after the first results on BTC and synthetic markets: the arms of
  `added()` (one weak prior at a time on the plain splines), and the scales
  0.3 and 0.2 of the roughness and of the coupling in `HELD_OUT`.
- The first runs started the B-spline arms from a center that was not flat
  (`fit`), and cut repairs by time before their ten steps on SPX. Both were
  fixed and everything was run again; only the second run is reported.
- On SPX, every arm but the main ones runs on every eighth day (16 days), not
  every fourth, for time, and the 60-step repairs are kept to the fits of
  `SLOW`.
- The SPX runs of the plain splines (group `plain`) and the held-out SPX runs
  cover every sixteenth day (8 days), and the 60-step repairs on SPX only
  `bare`, `level-raw` and `F11000`. They ran on a cluster node, the rest on
  the workstation; repair times are only compared within the main arms.
- The held-out scores on BTC of the scales added late (roughness 0.3,
  coupling 0.2) come from a separate run.
- `published.py` (the package's own tensor P-spline, between expiries as
  well) and `cases.py` were added after the SPX removals.
