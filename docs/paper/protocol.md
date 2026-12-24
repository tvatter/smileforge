# Protocol: which rule between two expiries?

Fixed on 24 December 2026, before the rules were run on any of the new data below. This file and the code that makes every table were pushed first; the new SPX quotes were requested after that. Whatever departs from the protocol later goes into its last section, with the reason.

## Question

Options are listed at a few expiries. A surface is fitted there, and a rule fills in the smile between two of them. We hide some expiries from the fit, price their quotes from their two fitted neighbors, and ask which rule comes closest.

**The rule under test.** Write k = log(K/F) for the log-strike and V = σ√T for the total volatility. Between two expiries, average V along the rays from the origin of the (k, V) plane, that is at equal k/V. The rule has no parameter. It was chosen for its theorem and with the development data in view, like the clock below, and does not change any more.

**The rule to beat** is the usual one: total variance linear in time at fixed strike.

## Data

| Name | Snapshots | Status |
| --- | --- | --- |
| `spx-dev` | SPX, end of day, 2 January to 27 June 2025 | development |
| `crypto-dev` | BTC and ETH on Deribit, 12:00 UTC, every 14th day from January to June 2025 | development |
| `spx-2023-24` | SPX, end of day, 1 June 2023 to 31 December 2024 | new, the main evidence. No quote of it was ever stored or scored. An access test on 23 December 2026 requested the monthly contracts of three days (1 June 2023, 2 January and 3 June 2024) and showed row counts and three sample rows |
| `eth-test` | ETH on Deribit, 12:00 UTC, every day from 1 July to 31 December 2025 | new for the rules, but not untouched: earlier benchmark runs (21 and 22 December 2026) scored the library's fits on it, with calls blended between expiries |

The SPX chains come from ThetaData (`python -m experiments.collect.theta_spx`): the last quotes of the day for the SPX and SPXW contracts, and the index close. `data/manifest.csv` records the SHA-256 of every snapshot, and the runner refuses any other file. The quotes themselves are not published.

These are left out, and nothing else is:

- early closes, whose end-of-day chains were nearly empty in 2025: 3 July and 24 November 2023, 3 July, 29 November and 24 December 2024;
- days for which the source has no chain or no index close;
- expiries less than 2 days or more than 3 years away, and expiries with fewer than 12 usable quotes. A usable quote is the out-of-the-money option at its strike (the put below spot, the call above) with a positive bid below its ask, and a mid price that has an implied volatility;
- SPX days on which two expiries fall at the same trading time. It happens when the market closes on a day that has a listed expiry, as on 9 January 2025. This removed 2, 3, 6 and 7 January 2025 from the development days and can remove 31 December 2024 from the new ones;
- in a design, the days on which it keeps fewer than three expiries or hides none;
- fits that the library rejects. Such a day leaves that design for every rule, and we report how many there are.

## Fit

`fit_lscw` with its defaults (branch `feat/spline-families`, commit 34d061d), on the quotes of the kept expiries only. The rules read its certified slices at those expiries. `fit_cvi`, with its defaults too, repeats everything as a check.

Forwards and discounts come from put-call parity at each expiry, the hidden ones included: the rules interpolate volatility, not forwards.

## Clock

**SPX runs on trading time.** From the close of the snapshot's day, every later trading day counts 1: 0.6 for its night and 0.4 for its session. Weekends and holidays count 0. A contract that settles at the close of the n-th trading day is n days away; one that settles at its open is n − 0.4 days away. We divide by 252 and restate the quotes so that their total variance does not change. An early close counts as a full day. The two weights were chosen on SPX development days, from a small grid: 0 to 1 for a closed day and 0.1 to 0.7 for the night.

The New York Stock Exchange is closed all day on these dates, and by the same rules in later years:

- 2023, from June: 19 June, 4 July, 4 September, 23 November, 25 December;
- 2024: 1 January, 15 January, 19 February, 29 March, 27 May, 19 June, 4 July, 2 September, 28 November, 25 December;
- 2025: 1 January, 20 January, 17 February, 18 April, 26 May, 19 June, 4 July, 1 September, 27 November, 25 December;
- 9 January 2025, a day of mourning announced on 30 December 2024. Snapshots up to that date count it as a trading day.

**ETH runs on calendar time**, as it trades around the clock.

Between two expiries the clock sets the at-the-money total variance, linearly, for every rule. So all rules agree at the money, and only the shape of the smile tells them apart.

## Designs

| Name | Kept | Hidden |
| --- | --- | --- |
| `one-out`, the full chain | all others | every third expiry from the third on, never the last |
| `monthlies`, SPX only | the monthly contracts, which settle at the open | every second one of the others between them |
| `thin-0.4`, `thin-0.8` | the first expiry, then each time the next one at least 0.4 (0.8) further in log √T | every second one of the others before the last kept |

T is calendar time here. The choice depends on expiry dates only, never on quotes.

## Rules

| Name | What is averaged | At equal |
| --- | --- | --- |
| **`rays`** | **V** | **k/V** |
| `rays-variance`, `rays-log` | V², log V | k/V |
| `strike` | V² | k |
| `shape` | V²/V(0)², with a weight linear in log V(0) | k/V(0) |
| `d1`, `d2` | V | d₁, d₂ |
| `quantiles` | strikes | risk-neutral probability |
| `blend` | call prices | K/F |
| `library` | the surface that smileforge publishes: the blend, with four certified slices inserted in each gap | |

`src/experiments/benchmark/rules.py` defines them, without using the library's own interpolation.

## Error

The error of a quote is the distance of the model price outside the bid-ask spread, in half-spreads (a half-spread is at least half a tick). The error of a day is the mean over its hidden quotes. Tables give the mean over days.

Every error is computed twice, to separate level from shape: with the at-the-money variance that the clock gives, and with that of the hidden expiry itself, cut to the range of its two neighbors.

## Primary claims

All four use LSCW. A difference is `rays` minus `strike`, paired by day. Its 95% interval comes from 10,000 resamples of whole ISO weeks (percentiles, numpy `default_rng(0)`). "Beyond two weeks" means hidden expiries more than 14 calendar days away.

| | Claim | Where | It passes if |
| --- | --- | --- | --- |
| a | On sparse chains, rays are better beyond two weeks | SPX: `thin-0.4` and `thin-0.8`, one test each. ETH: `thin-0.8` | the mean error is at least 10% lower and the interval of the difference is below zero |
| b | On the full chain, nothing is lost | `one-out` on SPX | the two mean errors are within 0.005 half-spreads |
| | | `one-out` on ETH | the mean error of rays is at most 0.005 higher |
| c | The theorem applies to real smiles | every gap of every fit, SPX and ETH | its conditions hold, and no average along rays has a negative density or a calendar violation |
| d | The clock matters more than the rule | `one-out` on SPX, rays | the error in trading time is at most half of that in calendar time, on the same days |

- (a) uses `thin-0.8` only on ETH. Its own chain is already spaced by about 0.3 in log √T, so `thin-0.4` hides one or two expiries a day, and there rays were not better on development data (0.303 against 0.310 for BTC and ETH, 0.180 against 0.151 for ETH alone). That design is reported with the secondary results.
- On ETH, (b) asks only that rays are not worse, because they were clearly better there on development data and a tie would be the wrong target.
- The conditions in (c) are V² − kVV′ ≤ 24, replaced by a bound on k/V where both wings are straight (`rules.conditions`). Densities and calendar order are checked at five dates per gap, on more than 3,000 rays that reach 60 times beyond the end knots, with a tolerance of 10⁻⁹.
- Every line stands alone. Nothing is averaged over data sets, and we report every line, passed or not.

## Secondary results

They are labeled as secondary, and carry no pass rule:

- `thin-0.4` on ETH;
- the same comparisons by maturity (0–14, 14–60, 60–180 and over 180 days), by region of strikes (up to 1, 1 to 2.5 and beyond 2.5 standard deviations) and by width of the gap;
- rays against every other rule;
- the errors with the hidden expiry's own level;
- claims (a) to (c) with CVI as the fit.

If another rule does better on the new data, we say so. We do not switch to it.

## Development results

The same code gives these numbers on the development data, on which the rule was chosen. The new data has to confirm them.

| Claim | On | `rays` | `strike` | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a | SPX, `thin-0.4`, beyond two weeks | 0.209 | 0.330 | −37% | −0.160 to −0.084 | 103 of 117 | yes |
| a | SPX, `thin-0.8`, beyond two weeks | 1.088 | 1.819 | −40% | −0.921 to −0.539 | 105 of 117 | yes |
| b | SPX, full chain | 0.0559 | 0.0564 | −1% | −0.0015 to 0.0005 | 73 of 117 | yes |
| c | SPX, 17,639 gaps | | | | no failure | | yes |
| d | SPX, full chain, trading against calendar time | 0.056 | 0.282 (calendar) | −80% | −0.258 to −0.194 | 116 of 117 | yes |
| a | BTC and ETH, `thin-0.8`, beyond two weeks | 1.429 | 1.813 | −21% | −0.744 to −0.061 | 8 of 11 | yes |
| b | BTC and ETH, full chain | 0.508 | 0.580 | −12% | −0.109 to −0.036 | 12 of 13 | yes |
| c | BTC and ETH, 476 gaps | | | | no failure | | yes |

Two things already speak against the rule there. On SPX, hidden expiries within two weeks are priced worse than at fixed strike when the chain is thinned (0.832 against 0.782 at 0.4, and 1.738 against 1.365 at 0.8), which is why claim (a) starts at two weeks. And `rays-log` and `shape` are slightly more accurate than `rays` on SPX (0.278 and 0.277 against 0.294 on `thin-0.4`), although the conditions of claim (c) do not make them safe.

## Later parts, not run yet

### Single stocks

**Question.** Does the gain show on chains that are sparse by themselves?

**Names.** The members of the S&P 500 or the Nasdaq-100 on 1 June 2023 that paid no dividend from then to December 2025 and had weekly options throughout. The list is made from index membership, dividend records and listed expiries, and committed before any quote is read.

**Development data.** A pilot has already used 43 announcements of 13 names (AMZN, NVDA, META, GOOGL, TSLA, NFLX, AMD, PLTR, COIN, SNAP, ROKU, SMCI and CRWD) and 32 windows of ordinary days. These announcements and windows are left out of the test.

**Dates.** Announcements from June 2023 to December 2025, with their time taken from the company's Form 8-K. Two windows for each:

- *before*: the last four closes before the release;
- *ordinary*: three closes from the 15th calendar day after it, so that no expiry used spans another announcement.

**Quotes.** Calls only, at all strikes: without a dividend before expiry, an American call is worth its European one, while a put is not. The forward comes from put-call parity near the money, once the early-exercise value of the puts, from a binomial tree, is taken off (it was a median of 0.01 to 0.07 half-spreads there in the pilot). The discount comes from the overnight rate. Expiries of 2 to 70 days, with at least 6 usable quotes.

**Designs.** With the expiries after the release: hide the second one, or fit only the first and the last and hide those between. A third design has the release between the two fitted expiries.

**Rules.** Those above, and one more competitor: fixed strike after the event is taken out. The release's variance is the jump in the at-the-money term structure that is left when the rest grows linearly in trading time. It is removed before the interpolation, and added back for dates after the release.

**Error.** As above, with the hidden expiry's own level only, since no clock knows the size of the event.

**Pass rule.** For the first two designs, before announcements and on ordinary days: rays at least 10% below fixed strike, with a 95% interval below zero, resampling whole announcements. For the third design there is no claim: in the pilot the two rules tied, rays being better near the money and worse beyond two standard deviations.

### What the choice of rule is worth in money

For every day of `spx-2023-24`, on the full chain and on `thin-0.4`, at every hidden date and for each rule with the clock's level:

- a digital call at −1, 0 and 1 standard deviations;
- a variance swap, from the strip of out-of-the-money options;
- an at-the-money call that starts at the hidden date and ends at the next kept expiry, priced under the local volatility of the rule's surface;
- that local volatility itself, at 0, ±1 and ±2 standard deviations.

We report the differences between rules in volatility points, and as a share of the bid-ask spread of the same product: the tightest call spread around the strike for a digital, the strip's own spreads for a variance swap, the nearest at-the-money options for the rest. For the first two products the hidden quotes also give the market's value, so we report which rule comes closer. This part describes; it has no pass rule.

## Deviations

1. **Index closes of 2023.** Decided on 24 December 2026, before the option quotes were requested (the access test above apart). ThetaData's free plan has option chains from June 2023 but the index from January 2024 only. The closes of June to December 2023 come from FRED's series SP500 instead, with 3 July and 24 November 2023 as early closes. The two sources agree to the cent on all 502 trading days of 2024 and 2025. The close decides only which side of a strike is read, put or call, and which strikes near the money give the forward. As a check, the claims are also reported for 2023 and 2024 apart.
