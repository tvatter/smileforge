# Protocol: which rule between two expiries?

There are five rounds. The first two were fixed on 24 December 2026, the others on 25 December.

1. **The first round** goes down to "Results of the first round". Its main claim failed on new SPX data. Its text, apart from those results, is the one pushed before that data was requested (commits 6069247 and 468daf1).
2. **The second round** starts at "Second round". It changes one thing, the at-the-money level between two expiries, and tests it on other new data. Every claim passed: see "Results of the second round".
3. **The third round** starts at "Third round". It is about the two coins only, and gives them a clock that slows down at weekends. That clock did not help, but the rule passed again: see "Results of the third round".
4. **The fourth round** starts at "Fourth round". It tests the second round's rule on two other indexes, the Nasdaq-100 and the Russell 2000. One claim fails, that nothing is lost on the full chain, by a small margin on the Russell 2000. The others hold: see "Results of the fourth round".
5. **The fifth round** starts at "Fifth round". It is about single stocks, before announcements of results and on ordinary days. Every claim passed, but before announcements most of the gain comes from one name: see "Results of the fifth round".

A review of the paper later asked for a few more numbers. They carry no claim and are in "Additions after a review". On 26 December everything ran once more with corrected forwards. Its numbers are in "The final run". On 29 December CVI became the main fit of the paper in place of LSCW, with everything else as it was: see "Another main fit". Later that day everything ran again with CVI and raw SVI as published, without a check of the smiles and without LSCW. The paper has the numbers of that run: see "The fits as published".

Each time, this file and the code that makes every table were pushed before the new quotes were requested or exported. GitHub's log of pushes gives the times, here in UTC. The times of commits, downloads and runs further down are local, one hour ahead of UTC. On 24 December 2026: 20:51:58 and 20:57:33 for the first round, 22:32:16 for the second and 23:30:39 for the third. On 25 December: 11:40:14 for the fourth and 12:51:56 for the fifth. The commits named below stay available under the tags `paper-evidence-*`. Whatever departs from the protocol goes into the section "Deviations", with the reason.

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

`fit_lscw` with its defaults (branch `feat/spline-families`, commit 34d061d), on the quotes of the kept expiries only. The rules read its certified slices at those expiries. `fit_cvi`, with its defaults too, repeats everything as a check. The default prior of `fit_lscw` on the shape became ten times weaker after the runs (a standard deviation of 30 instead of 3), and this evaluation keeps the 3 that was fixed here before the new data (`rules_run.lscw`). The smoothing penalty and the coupling between expiries changed later too, and `rules_run.py` keeps the earlier version.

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

## Results of the first round

Run on 24 December 2026 at commit 8ae505d.

| Claim | On | `rays` | `strike` | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a | SPX 2023–24, `thin-0.4`, beyond two weeks | 0.673 | 0.633 | +6% | 0.014 to 0.067 | 151 of 393 | **no** |
| a | SPX 2023–24, `thin-0.8`, beyond two weeks | 2.863 | 2.542 | +13% | 0.164 to 0.475 | 133 of 391 | **no** |
| b | SPX 2023–24, full chain | 0.0803 | 0.0808 | −1% | −0.0019 to 0.0013 | 229 of 392 | yes |
| c | SPX 2023–24, 58,246 gaps | | | | no failure | | yes |
| d | SPX 2023–24, full chain, trading against calendar time | 0.0803 | 0.253 (calendar) | −68% | −0.186 to −0.160 | 388 of 392 | yes |
| a | ETH, `thin-0.8`, beyond two weeks | 0.525 | 0.719 | −27% | −0.241 to −0.151 | 156 of 182 | yes |
| b | ETH, full chain | 0.254 | 0.304 | −17% | −0.062 to −0.039 | 154 of 184 | yes |
| c | ETH, 3,772 gaps | | | | no failure | | yes |

**The main claim fails on SPX**, in 2023 (+11% and +17%) and in 2024 (+5% and +10%), and with CVI as the fit too. The other claims hold.

**The cause is the level at the money, not the shape of the smile.** Beyond two weeks on SPX 2023–24:

- With the hidden expiry's own level, rays come much closer than fixed strike: 0.154 against 0.419 on `thin-0.4` (better on 388 of 393 days), and 0.620 against 1.983 on `thin-0.8` (388 of 391).
- The level that the clock gives, linear in trading time, was too high at 79% and 89% of the hidden expiries, by 0.8% and 2.9% of the volatility on average.
- At fixed strike the skew in between comes out too flat, at 85% and 96% of these expiries. This lowers the puts, which are most of the quotes, and so hides part of a level that is too high. Along rays the error of the skew is 24% and 38% smaller on average, and that of the level shows.

## Second round

### What changes

Only the at-the-money level between two expiries. In the first round, total variance at the money was linear in the clock. Now it is a power of it. If w₀ and w₁ are the at-the-money total variances of the two expiries, at the clock times t₀ and t₁, then

> w(t) = w₀ (t/t₀)^p, with p = log(w₁/w₀) / log(t₁/t₀).

So log w is linear in log t. This level uses the two neighbors only and has no parameter. It increases with t and stays between w₀ and w₁, and it is exact when volatility does not depend on maturity. The theorem holds for any increasing level, so averages along rays stay free of arbitrage.

**The rule under test** is `rays` with this level. **The rule to beat** stays the usual one, total variance linear in time at fixed strike. Fit, clock, designs and errors are those of the first round.

### How the level was chosen

On data already used, after the first round had failed. The table gives the mean size of the error of the at-the-money volatility, in percent, at hidden SPX expiries beyond two weeks: first for June 2023 to December 2024, then for January to June 2025.

| Level between two expiries | Uses | `thin-0.4` | `thin-0.8` | `monthlies` | full chain |
| --- | --- | --- | --- | --- | --- |
| total variance linear in time (first round) | 2 expiries | 1.34, 0.66 | 3.41, 1.68 | 1.10, 0.74 | 0.43, 0.26 |
| **total variance a power of time** | 2 expiries | 0.98, 0.54 | 1.74, 1.09 | 1.03, 0.58 | 0.42, 0.25 |
| V linear in √t | 2 expiries | 1.12, 0.57 | 2.48, 1.24 | 1.04, 0.64 | 0.42, 0.25 |
| volatility linear in log t | 2 expiries | 1.00, 0.55 | 1.83, 1.17 | 1.04, 0.57 | 0.42, 0.25 |
| volatility linear in √t | 2 expiries | 1.00, 0.63 | 1.76, 1.53 | 1.08, 0.64 | 0.42, 0.25 |
| six smooth curves (range) | all expiries | 0.96–1.00, 0.52 | 1.63–1.69, 1.04–1.12 | 1.03–1.10, 0.54–0.61 | 0.45–0.57, 0.26–0.35 |

The six curves are monotone cubics of total variance in time, with and without the origin, of volatility in log t and of log w in log t, and a natural cubic spline and Akima's curve of volatility in log t.

The power of time is the best of the levels that use two expiries, or within 0.01 of the best. The curves through all expiries are slightly better on thinned chains and worse on the full chain. Two levels were then tried on prices, the power of time and one of the curves (the monotone cubic with the origin), and the curve was again worse on the full SPX chain, though better on that of BTC and ETH.

### Data

| Name | Snapshots | Status |
| --- | --- | --- |
| `spx-2026` | SPX, end of day, 2 January to 18 December 2026 | new, the main evidence. No quote of these days was requested before this text was pushed. The set ends there because we had already looked at the days after it: a Yahoo snapshot of 21 December and ThetaData's row counts for 21 and 22 December |
| `btc-test` | BTC on Deribit, 12:00 UTC, every day from 1 July to 31 December 2025 | not untouched. The library's own benchmark scored its fits there, between expiries too, and on 24 December 2026 also averages along rays with the linear level (0.759, against 0.911 for the usual rule, on its own choice of hidden expiries). New for the power of time and for `thin-0.8` |

What is left out follows the rules of the first round. In 2026 that is the early close of 27 November. The exchange is closed all day on 1 January, 19 January, 16 February, 3 April, 25 May, 19 June, 3 July, 7 September, 26 November and 25 December 2026.

### Claims

All use LSCW, with days paired and weeks resampled as in the first round.

| | Claim | Where | It passes if |
| --- | --- | --- | --- |
| 2a | On sparse chains, the rule under test beats the usual one beyond two weeks | SPX: `thin-0.4` and `thin-0.8`, one test each. BTC: `thin-0.8` | its mean error is at least 10% lower and the interval of the difference is below zero |
| 2b | That is not the level alone: rays also beat fixed strike when both have the new level | the same three | the same |
| 2c | On the full chain, nothing is lost | `one-out`. SPX: all maturities. BTC: beyond two weeks | its mean error is at most 0.005 half-spreads above that of the usual rule |
| 2d | The theorem applies to real smiles | every gap of every fit | its conditions hold, and no average along rays has a negative density or a calendar violation |

- (2c) starts at two weeks on BTC because the new level is worse below. On the full chain of ETH, July to December 2025, the error within two weeks was 0.940, against 0.532 along rays with the linear level and 0.611 for the usual rule. We report the short end with the secondary results.
- As before, every line stands alone, and we report every line, passed or not. Both rounds go into the paper whatever comes out, and the rule and its level do not change after this one.

### Secondary results

These carry no pass rule:

- claims (a) to (d) of the first round, on the new data;
- the errors by maturity with both levels, the first two weeks included;
- the error of the at-the-money volatility with both levels;
- the error of the skew at the money, with the hidden expiry's own level;
- `monthlies` on SPX and `thin-0.4` on BTC;
- the other rules with the new level;
- claims (2a) to (2d) with CVI as the fit.

### A prediction

At the same level, rays and fixed strike differ in the skew they give in between. Suppose that V·V′ at the money grows with maturity like V^g. When volatility is about constant, this means that the skew of implied volatility decays like T^(g/2 − 1): like 1/√T for g = 1, and not at all for g = 2. For two expiries close to each other, rays then make the smaller error in the skew if g is below 3/2, and fixed strike if g is above 3/2.

On the SPX days already used, g and the change in error from fixed strike to rays, both with the new level, were:

| | 2–14 days | 14–60 days | 60–180 days | over 180 days |
| --- | --- | --- | --- | --- |
| g, June 2023 to December 2024 | 1.85 | 1.66 | 1.34 | 1.13 |
| change on `thin-0.4`, `thin-0.8` | +2%, +11% | −4%, −2% | −43%, −59% | −55%, −65% |
| g, January to June 2025 | 1.69 | 1.49 | 1.26 | 0.94 |
| change on `thin-0.4`, `thin-0.8` | +7%, +28% | −18%, −32% | −71%, −65% | −74%, −66% |

For SPX in 2026 we expect the same: g above 3/2 and no gain within two weeks, g below 3/2 and a clear gain beyond 60 days.

### The same claims on data already used

The level was chosen on these days, so this table confirms nothing. The new data has to. Fixed strike has the linear level in (2a) and (2c), and the new one in (2b).

| Claim | On | rays, new level | fixed strike | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2a | SPX, June 2023 to December 2024, `thin-0.4`, beyond two weeks | 0.404 | 0.633 | −36% | −0.256 to −0.200 | 364 of 393 | yes |
| 2a | SPX, June 2023 to December 2024, `thin-0.8`, beyond two weeks | 1.154 | 2.542 | −55% | −1.511 to −1.259 | 378 of 391 | yes |
| 2b | SPX, June 2023 to December 2024, `thin-0.4`, beyond two weeks | 0.404 | 0.598 | −32% | −0.213 to −0.175 | 375 of 393 | yes |
| 2b | SPX, June 2023 to December 2024, `thin-0.8`, beyond two weeks | 1.154 | 2.101 | −45% | −1.038 to −0.857 | 371 of 391 | yes |
| 2c | SPX, June 2023 to December 2024, full chain | 0.0791 | 0.0808 | −2% | −0.0040 to 0.0010 | 191 of 392 | yes |
| 2d | SPX, June 2023 to December 2024, 58,246 gaps | | | | no failure | | yes |
| 2a | SPX, January to June 2025, `thin-0.4`, beyond two weeks | 0.164 | 0.330 | −50% | −0.193 to −0.138 | 112 of 117 | yes |
| 2a | SPX, January to June 2025, `thin-0.8`, beyond two weeks | 0.828 | 1.819 | −54% | −1.129 to −0.850 | 114 of 117 | yes |
| 2b | SPX, January to June 2025, `thin-0.4`, beyond two weeks | 0.164 | 0.365 | −55% | −0.253 to −0.155 | 116 of 117 | yes |
| 2b | SPX, January to June 2025, `thin-0.8`, beyond two weeks | 0.828 | 1.906 | −57% | −1.298 to −0.873 | 116 of 117 | yes |
| 2c | SPX, January to June 2025, full chain | 0.0540 | 0.0564 | −4% | −0.0059 to 0.0007 | 67 of 117 | yes |
| 2d | SPX, January to June 2025, 17,639 gaps | | | | no failure | | yes |
| 2a | ETH, July to December 2025, `thin-0.8`, beyond two weeks | 0.367 | 0.719 | −49% | −0.493 to −0.225 | 152 of 182 | yes |
| 2b | ETH, July to December 2025, `thin-0.8`, beyond two weeks | 0.367 | 0.557 | −34% | −0.232 to −0.151 | 157 of 182 | yes |
| 2c | ETH, July to December 2025, full chain, beyond two weeks | 0.127 | 0.184 | −31% | −0.082 to −0.034 | 131 of 184 | yes |
| 2d | ETH, July to December 2025, 3,772 gaps | | | | no failure | | yes |
| 2a | BTC and ETH, January to June 2025, `thin-0.8`, beyond two weeks | 0.795 | 1.813 | −56% | −1.549 to −0.608 | 11 of 11 | yes |
| 2b | BTC and ETH, January to June 2025, `thin-0.8`, beyond two weeks | 0.795 | 1.277 | −38% | −0.841 to −0.161 | 10 of 11 | yes |
| 2c | BTC and ETH, January to June 2025, full chain, beyond two weeks | 0.309 | 0.580 | −47% | −0.377 to −0.164 | 11 of 13 | yes |
| 2d | BTC and ETH, January to June 2025, 476 gaps | | | | no failure | | yes |

## Results of the second round

Run on 24 December 2026, from 23:52 on, at commit d3a809c. The 243 SPX chains of 2 January to 18 December 2026 arrived complete between 23:32 and 23:50 on 24 December, after this protocol was pushed (8c99d6c, 23:32:14). The early close of 27 November is left out, and no fit failed.

**Every claim passes.**

| Claim | On | rays, new level | fixed strike | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2a | SPX 2026, `thin-0.4`, beyond two weeks | 0.307 | 0.604 | −49% | −0.332 to −0.264 | 237 of 242 | yes |
| 2a | SPX 2026, `thin-0.8`, beyond two weeks | 1.082 | 2.987 | −64% | −2.104 to −1.721 | 240 of 242 | yes |
| 2b | SPX 2026, `thin-0.4`, beyond two weeks | 0.307 | 0.682 | −55% | −0.421 to −0.333 | 242 of 242 | yes |
| 2b | SPX 2026, `thin-0.8`, beyond two weeks | 1.082 | 3.014 | −64% | −2.117 to −1.760 | 242 of 242 | yes |
| 2c | SPX 2026, full chain | 0.0636 | 0.0679 | −6% | −0.0067 to −0.0019 | 155 of 242 | yes |
| 2d | SPX 2026, 36,703 gaps | | | | no failure | | yes |
| 2a | BTC, `thin-0.8`, beyond two weeks | 1.234 | 4.101 | −70% | −3.571 to −2.184 | 178 of 182 | yes |
| 2b | BTC, `thin-0.8`, beyond two weeks | 1.234 | 1.807 | −32% | −0.653 to −0.494 | 175 of 182 | yes |
| 2c | BTC, full chain, beyond two weeks | 0.580 | 1.363 | −57% | −1.096 to −0.505 | 166 of 184 | yes |
| 2d | BTC, 3,733 gaps | | | | no failure | | yes |

With CVI as the fit every claim passes too, with nearly the same numbers.

Secondary results:

- **Shape alone.** With the hidden expiry's own level, rays come much closer than fixed strike on SPX beyond two weeks: 0.090 against 0.529 on `thin-0.4` and 0.649 against 2.895 on `thin-0.8`, better on all 242 days in both.
- **The first round's claims** hold on SPX 2026 as well. With the linear level, rays are 14% and 10% better than the usual rule on the two thinned chains, so claim (a), which failed on 2023–24, passes here. The full chain is a tie (0.0673 against 0.0679), and trading time beats calendar time (0.067 against 0.341).
- **By maturity.** Each cell gives rays with the new level / fixed strike with the new level / the usual rule:

| | 2–14 days | 14–60 days | 60–180 days | over 180 days |
| --- | --- | --- | --- | --- |
| SPX 2026, full chain | 0.350 / 0.355 / 0.370 | 0.027 / 0.027 / 0.027 | 0.008 / 0.009 / 0.011 | 0.011 / 0.012 / 0.014 |
| SPX 2026, `monthlies` | 0.903 / 0.884 / 1.503 | 0.319 / 0.499 / 0.515 | 0.010 / 0.020 / 0.012 | 0.011 / 0.011 / 0.011 |
| SPX 2026, `thin-0.4` | 1.080 / 0.976 / 1.047 | 0.315 / 0.422 / 0.433 | 0.108 / 0.613 / 0.684 | 0.565 / 1.253 / 0.820 |
| SPX 2026, `thin-0.8` | 1.886 / 1.686 / 1.984 | 0.895 / 1.868 / 1.863 | 0.903 / 3.367 / 3.846 | 1.508 / 4.445 / 3.558 |
| BTC, full chain | 0.697 / 0.800 / 0.569 | 0.592 / 0.766 / 1.342 | 0.664 / 0.726 / 1.596 | 0.103 / 0.101 / 0.188 |
| BTC, `thin-0.4` | 0.845 / 0.882 / 0.795 | 0.446 / 0.540 / 0.951 | 0.786 / 0.873 / 2.122 | 0.152 / 0.154 / 0.149 |
| BTC, `thin-0.8` | 1.141 / 1.269 / 0.998 | 1.074 / 1.636 / 3.880 | 1.449 / 1.956 / 4.201 | 0.512 / 0.975 / 1.548 |

- **The short end is the weak spot.** Within two weeks rays are 11% and 12% worse than fixed strike on the thinned SPX chains at the same level, and on BTC the new level is worse than the linear one: on the full chain the error along rays is 0.697, against 0.457 with the linear level and 0.569 for the usual rule.
- **Other rules.** With the new level, `rays-log` and `shape` are again slightly more accurate than `rays` on SPX (0.378 and 0.377 against 0.413 on `thin-0.4`, all maturities), and `d2` beats it at long maturities (1.192 against 1.508 beyond 180 days on `thin-0.8`). None of them is safe for all smiles. We do not switch.

**The prediction** holds where g is far from 3/2, and is half right at the short end:

| | 2–14 days | 14–60 days | 60–180 days | over 180 days |
| --- | --- | --- | --- | --- |
| g, with its 95% interval | 1.48 (1.41 to 1.55) | 1.28 (1.24 to 1.32) | 1.19 (1.16 to 1.21) | 1.03 (1.00 to 1.06) |
| change on `thin-0.4`, `thin-0.8` | +11%, +12% | −25%, −52% | −82%, −73% | −55%, −66% |

Beyond 60 days g is well below 3/2, and rays cut the error by more than half. Within two weeks there is no gain, as we expected, but g is close to 3/2 and not above it. With the hidden expiry's own level, the two rules are within 9% of each other there.

## Third round

Fixed on 25 December 2026, before any of its snapshots was exported. It is about the two coins only.

### What changes

Only the clock of the coins. It was calendar time so far, and the second round left a weak spot there: within two weeks the new level was worse than the linear one. We looked for the cause on the data already used, BTC and ETH from July to December 2025. The coins trade at weekends but move less. Where more than 35% of the time from the first neighbor to the hidden expiry fell on a weekend, the new level was 7.3% (BTC) and 5.9% (ETH) too high on average. Where none of it did, it was 3.6% and 3.5% too low.

So the clock slows down at weekends: a Saturday or a Sunday, UTC, counts 0.4 of a weekday. Time is rescaled so that a week counts as much as on the calendar. **The rule under test and its level stay as they are**, and nothing changes for SPX.

### How the weight was chosen

On that same data. The table gives the mean size of the error of the at-the-money volatility, in percent, at hidden expiries within two weeks, first for BTC, then for ETH.

| Weight of a weekend day | full chain | `thin-0.4` | `thin-0.8` |
| --- | --- | --- | --- |
| 1 (calendar) | 2.69, 2.66 | 3.79, 3.35 | 3.85, 3.59 |
| 0.8 | 2.18, 2.06 | 3.06, 2.52 | 3.03, 2.75 |
| 0.6 | 1.74, 1.52 | 2.32, 1.73 | 2.33, 1.94 |
| **0.4** | 1.53, 1.29 | 1.82, 1.30 | 2.07, 1.59 |
| 0.2 | 1.72, 1.59 | 2.13, 2.12 | 2.64, 2.43 |
| *0.4, with the linear level* | 1.56, 1.35 | 2.08, 1.50 | 2.39, 1.66 |

### Data

| Name | Snapshots | Status |
| --- | --- | --- |
| `btc-2022-24` | BTC on Deribit, 12:00 UTC, every day from 1 January 2022 to 31 December 2024 | new for every error, level and clock, but not untouched: on 24 December 2026 a pilot searched these days for gaps in which the usual rule gives a negative density, and found none |
| `eth-2022-24` | ETH, the same days | the same |

They come from the quote cache that also gave the snapshots of 2025 (`experiments.collect.ome_export`), and the rules on what is left out are those of the first round. A day without quotes in the cache is left out.

### Claims

All use LSCW, all maturities from two days on together, and each coin alone. Days are paired and weeks resampled as before.

| | Claim | Where | It passes if |
| --- | --- | --- | --- |
| 3a | The slower weekends help where the second round was weak | rays with the new level, full chain within two weeks: this clock against calendar time | the mean error is at least 10% lower and the interval of the difference is below zero |
| 3b | On this clock the rule under test beats the usual one | full chain and `thin-0.8`, one test each | the same |
| 3c | It also beats fixed strike at the same level | full chain and `thin-0.8`, one test each | the same |
| 3d | The theorem applies to real smiles | every gap of every fit | its conditions hold, and no average along rays has a negative density or a calendar violation |

The usual rule in (3b) is linear in time on this clock too, so it gains from the slower weekends as well. Every line stands alone, we report every line, and there is no fourth round on the coins.

### Secondary results

- claims (2a) to (2d) on these data;
- errors by maturity, with both levels, and year by year;
- `thin-0.4`, and the other rules;
- claims (3b) to (3d) with CVI as the fit.

### The same claims on data already used

The weight was chosen on the first two of these data sets, so this table confirms nothing.

| Claim | On | rays, new level | against | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3a | BTC, July to December 2025, full chain, within two weeks | 0.350 | 0.697 | −50% | −0.471 to −0.219 | 95 of 149 | yes |
| 3b | BTC, July to December 2025, full chain | 0.471 | 1.019 | −54% | −0.722 to −0.382 | 166 of 184 | yes |
| 3b | BTC, July to December 2025, `thin-0.8` | 0.883 | 2.618 | −66% | −2.123 to −1.348 | 180 of 184 | yes |
| 3c | BTC, July to December 2025, full chain | 0.471 | 0.564 | −16% | −0.131 to −0.054 | 138 of 184 | yes |
| 3c | BTC, July to December 2025, `thin-0.8` | 0.883 | 1.283 | −31% | −0.452 to −0.347 | 174 of 184 | yes |
| 3d | BTC, July to December 2025, 4,843 gaps | | | | no failure | | yes |
| 3a | ETH, July to December 2025, full chain, within two weeks | 0.378 | 0.940 | −60% | −0.738 to −0.374 | 110 of 163 | yes |
| 3b | ETH, July to December 2025, full chain | 0.205 | 0.276 | −26% | −0.116 to −0.031 | 127 of 184 | yes |
| 3b | ETH, July to December 2025, `thin-0.8` | 0.430 | 0.648 | −34% | −0.304 to −0.135 | 137 of 184 | yes |
| 3c | ETH, July to December 2025, full chain | 0.205 | 0.250 | −18% | −0.056 to −0.034 | 154 of 184 | yes |
| 3c | ETH, July to December 2025, `thin-0.8` | 0.430 | 0.581 | −26% | −0.181 to −0.123 | 163 of 184 | yes |
| 3d | ETH, July to December 2025, 4,891 gaps | | | | no failure | | yes |
| 3a | BTC and ETH, January to June 2025, full chain, within two weeks | | | | none hidden there | | |
| 3b | BTC and ETH, January to June 2025, full chain | 0.280 | 0.580 | −52% | −0.405 to −0.194 | 12 of 13 | yes |
| 3b | BTC and ETH, January to June 2025, `thin-0.8` | 0.568 | 1.073 | −47% | −0.770 to −0.300 | 12 of 13 | yes |
| 3c | BTC and ETH, January to June 2025, full chain | 0.280 | 0.341 | −18% | −0.093 to −0.031 | 12 of 13 | yes |
| 3c | BTC and ETH, January to June 2025, `thin-0.8` | 0.568 | 0.857 | −34% | −0.473 to −0.126 | 11 of 13 | yes |
| 3d | BTC and ETH, January to June 2025, 612 gaps | | | | no failure | | yes |

## Results of the third round

Run on 25 December 2026, from 00:33 to 00:43, at commit 0441b31. The 1,096 snapshots of each coin, one for every day, were exported between 00:30:51 and 00:31:43, after this protocol was pushed (bc260aa, 00:30:37). No LSCW fit failed.

**The slower weekends did not help (3a), and against fixed strike at the same level the gain on the full chains is smaller than the 10% we had asked for (3c). The other claims pass.**

| Claim | On | rays, new level | against | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3a | BTC, full chain, within two weeks | 0.588 | 0.598 | −2% | −0.024 to 0.005 | 170 of 341 | **no** |
| 3b | BTC, full chain | 0.486 | 0.782 | −38% | −0.373 to −0.225 | 805 of 1096 | yes |
| 3b | BTC, `thin-0.8` | 0.917 | 1.734 | −47% | −0.979 to −0.665 | 828 of 1017 | yes |
| 3c | BTC, full chain | 0.486 | 0.521 | −7% | −0.047 to −0.024 | 687 of 1096 | **no** |
| 3c | BTC, `thin-0.8` | 0.917 | 1.101 | −17% | −0.217 to −0.152 | 794 of 1017 | yes |
| 3d | BTC, 26,299 gaps | | | | no failure | | yes |
| 3a | ETH, full chain, within two weeks | 0.588 | 0.575 | +2% | −0.009 to 0.035 | 114 of 274 | **no** |
| 3b | ETH, full chain | 0.549 | 0.784 | −30% | −0.295 to −0.179 | 737 of 1095 | yes |
| 3b | ETH, `thin-0.8` | 1.054 | 1.789 | −41% | −0.869 to −0.605 | 756 of 958 | yes |
| 3c | ETH, full chain | 0.549 | 0.598 | −8% | −0.060 to −0.038 | 726 of 1095 | **no** |
| 3c | ETH, `thin-0.8` | 1.054 | 1.226 | −14% | −0.200 to −0.144 | 720 of 958 | yes |
| 3d | ETH, 25,570 gaps | | | | no failure | | yes |

**What (3a) can and cannot say.** We looked at the calendar of the expiries only after the result. Every hidden expiry within two weeks of 2022 to 2024 is a Friday between two Fridays, a whole number of weeks away from both its neighbors. There the speed of weekends does not change a linear level at all, and hardly changes the new one, so these data could not decide the question. We should have checked this before choosing them. On the days of 2025 where the weight was chosen, 61% (BTC) and 71% (ETH) of the hidden expiries within two weeks are not whole weeks away from both neighbors, and the whole gain comes from them: 0.936 to 0.380 and 1.205 to 0.394, against 0.323 to 0.305 and 0.287 to 0.340 for the others. The slower weekends remain an explanation of the errors of 2025, not a tested claim. As announced, there is no fourth round on the coins.

Secondary results:

- **The claims of the second round** hold on these data. Beyond two weeks on `thin-0.8`, rays are 51% and 45% better than the usual rule, and 18% and 14% better than fixed strike at the same level. The first round's rule, with the linear level, is only 5% and 3% better than the usual rule there, so its claim (a) fails again.
- **By maturity.** Each cell gives rays with the new level / fixed strike with the new level / the usual rule:

| | 2–14 days | 14–60 days | 60–180 days | over 180 days |
| --- | --- | --- | --- | --- |
| BTC, full chain | 0.588 / 0.614 / 0.663 | 0.544 / 0.583 / 0.751 | 0.570 / 0.609 / 0.991 | 0.153 / 0.152 / 0.184 |
| BTC, `thin-0.4` | 0.520 / 0.594 / 0.663 | 0.569 / 0.585 / 0.724 | 0.652 / 0.716 / 1.077 | 0.264 / 0.264 / 0.318 |
| BTC, `thin-0.8` | 0.757 / 0.869 / 1.061 | 1.157 / 1.385 / 2.358 | 0.952 / 1.183 / 1.860 | 0.572 / 0.610 / 0.438 |
| ETH, full chain | 0.588 / 0.644 / 0.653 | 0.601 / 0.663 / 0.752 | 0.661 / 0.699 / 1.033 | 0.237 / 0.237 / 0.266 |
| ETH, `thin-0.4` | 0.567 / 0.624 / 0.657 | 0.576 / 0.605 / 0.699 | 0.746 / 0.791 / 1.099 | 0.424 / 0.413 / 0.547 |
| ETH, `thin-0.8` | 0.804 / 0.928 / 1.063 | 1.225 / 1.420 / 2.225 | 1.202 / 1.414 / 2.176 | 1.019 / 1.037 / 1.168 |

- **Year by year.** Each cell gives the change of rays with the new level from the usual rule, then from fixed strike at the same level:

| | 2022 | 2023 | 2024 |
| --- | --- | --- | --- |
| BTC, full chain | −34%, −14% | −40%, −2% | −38%, −6% |
| BTC, `thin-0.8` | −48%, −26% | −48%, −17% | −46%, −12% |
| ETH, full chain | −16%, −9% | −39%, −9% | −32%, −6% |
| ETH, `thin-0.8` | −34%, −18% | −47%, −13% | −41%, −12% |

- **Other rules.** `rays-log` and `shape` are again slightly more accurate than `rays`, by less than 2% beyond two weeks.
- **CVI as the fit** gives nearly the same numbers and the same outcome of (3b) to (3d). It refuses 3 chains of BTC and 18 of ETH, in which a quote has a bid below its intrinsic value and an ask of the whole forward.
- **The condition.** The largest V² − kVV′ is 4.8, against the bound of 24.

## Fourth round

Fixed on 25 December 2026, before any of its quotes was requested, except those of the access test below. Only the markets are new. The rule under test, its level, the fit, the clock, the designs and the errors are those of the second round, and the rule to beat is still the usual one.

### Data

| Name | Snapshots | Status |
| --- | --- | --- |
| `ndx` | options on the Nasdaq-100 index, end of day, 2 June 2023 to 18 December 2026 | new. No quote of them was ever stored or scored here |
| `rut` | options on the Russell 2000 index, the same days | the same |

Both are European and settle in cash: the contracts with the roots NDX and RUT at the open, those with the roots NDXP and RUTW at the close. They come from the same source as the SPX chains (`python -m experiments.collect.theta_spx --index NDX`). An access test requested the four roots on 1 June 2023, and that day is left out. We tried the whole evaluation on it, and looked at counts only, at no error of a rule. From 9 February 2026 on, RUT options trade until 17:00 instead of 16:15, so their last quotes are later.

What is left out follows the rules of the first round. The early closes from 2025 on are 3 July, 28 November and 24 December 2025 and 27 November 2026. One rule is new: all strikes of these options are multiples of 5 points, so records at any other strike are left out, and we count them. On one SPX day, 9 July 2024, the source has thousands of records at strikes that no contract has, and the library refuses most fits of that day. The SPX data keep these records, because they were scored with them (deviation 10 changes this for later runs).

**These markets are not independent of SPX.** Both indexes move with it, and the level of the rule was chosen on SPX days from June 2023 to June 2025. So every claim has to hold twice: on all days, and on the days from 1 July 2025 on, on which nothing was chosen for any index.

**The level of the index** only decides which option is read at a strike, the put or the call, and which strikes near the money give the forward. For SPX it is the close. Here the options themselves give it, because at the strike where a call and a put cost the same, the strike equals the forward. We take the first expiry that is at least two days away and has ten strikes with two-sided quotes of both. The level is the median of K + C − P over the five of them at which the two mid prices are closest.

We compared this level with the close on the SPX days already used. On 883 days it is 3 basis points higher on average, with a standard deviation of 16. On 12 days spread over January to June 2025 we also compared the errors. The mean errors of rays and of fixed strike change by less than 3%, both in the same direction, and on every day and chain the better of the two stays the better one.

### Claims

All use LSCW, with days paired and weeks resampled as before. Each line is tested on each index alone.

| | Claim | Where | It passes if |
| --- | --- | --- | --- |
| 4a | On sparse chains, the rule under test beats the usual one beyond two weeks | `thin-0.4` and `thin-0.8`, one test each | its mean error is at least 10% lower and the interval of the difference is below zero |
| 4b | That is not the level alone: rays also beat fixed strike at the same level | the same two, once with the new level for both and once with the hidden expiry's own | the same |
| 4c | On the full chain, nothing is lost | `one-out`, all maturities | its mean error is at most 0.005 half-spreads above that of the usual rule |
| 4d | The theorem applies to real smiles | every gap of every fit | its conditions hold, and no average along rays has a negative density or a calendar violation |
| 4e | The local volatility of a sparse chain is closer to that of the full chain | `thin-0.4` and `thin-0.8`, beyond two weeks, one test each | its mean error is at least 10% lower than with the usual rule and the interval of the difference is below zero |

As before, every line stands alone, we report every line, passed or not, and the rule does not change afterwards.

**The error in (4e).** It is taken at every hidden expiry j beyond two weeks that has another expiry of the full chain on each side, at most as far as the two kept neighbors: t₊ is the closest one that is at least 15% later on the clock, t₋ the closest one that is at least 13% earlier.

- The local variance at the log-strike k is (∂w/∂t)/g. Here w is the total variance, g is Durrleman's function of the smile at t_j, and ∂w/∂t is (w(t₊) − w(t₋))/(t₊ − t₋) at equal k. Derivatives in k are central differences of 0.05 V_j(0).
- The reference takes the full chain's own fitted smiles at the three times. A rule takes what it gives there between the two kept neighbors. So the differences in time and strike are the same for all.
- The strikes are k = z V_j(0) with z = −2, −1, 0, 1, 2 and V_j(0) of the full chain. A negative local variance counts as zero.
- The error is the mean over the five strikes of the distance between the two local volatilities, in volatility points. The error of a day is the mean over its hidden expiries.

This definition was tried on 27 days of `spx-2026`. The rule under test was closer to the reference than the usual one on 26 of them with `thin-0.4` and on 27 with `thin-0.8`.

### Secondary results

These carry no pass rule:

- all claims with CVI as the fit;
- errors by maturity, the first two weeks included, and year by year;
- `monthlies`;
- the other rules, with four more that the reviews of the paper asked for (see "Deviations"), and for each rule the number of gaps in which it gives a negative density at some weight;
- the errors in volatility points, and the share of the hidden quotes whose spread contains the model price;
- the prediction of the second round on the skew.

## Results of the fourth round

Run on 25 December 2026, from 14:22 to 15:20, at commit 9bda73f, and the report from 20:01 to 20:10. The quotes arrived between 12:41 and 14:20, after this round was pushed (a4327bc, 12:40:14). Of the 891 chains of each index, nine early closes are left out, one day of NDX without a forward (deviation 7) and the five days with two expiries at one trading time (31 December 2024 and 2, 3, 6 and 7 January 2025). That leaves 876 days of NDX and 877 of RUT. No LSCW fit failed. On NDX, 566 records are off the grid of strikes and left out, on RUT none.

**Claim (4c) fails on the Russell 2000. The other claims hold on both indexes, on all days and from 1 July 2025 on.** On the full chain of RUT the error is 0.0995 against 0.0943 with the usual rule. The difference, 0.0052 half-spreads, is just above the 0.005 that we allowed, and its interval, 0.0022 to 0.0088, does not contain zero. From July 2025 on it is 0.0010, and the claim passes there, but every claim had to hold twice.

On all days:

| Claim | On | rays, new level | against | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4a | NDX, `thin-0.4`, beyond two weeks | 0.338 | 0.478 | −29% | −0.161 to −0.120 | 752 of 876 | yes |
| 4a | NDX, `thin-0.8`, beyond two weeks | 0.860 | 1.611 | −47% | −0.832 to −0.672 | 816 of 876 | yes |
| 4b | NDX, `thin-0.4`, beyond two weeks, new level | 0.338 | 0.464 | −27% | −0.148 to −0.104 | 789 of 876 | yes |
| 4b | NDX, `thin-0.8`, beyond two weeks, new level | 0.860 | 1.528 | −44% | −0.759 to −0.581 | 839 of 876 | yes |
| 4b | NDX, `thin-0.4`, beyond two weeks, own level | 0.123 | 0.277 | −56% | −0.183 to −0.127 | 841 of 876 | yes |
| 4b | NDX, `thin-0.8`, beyond two weeks, own level | 0.287 | 1.182 | −76% | −1.011 to −0.783 | 871 of 876 | yes |
| 4c | NDX, full chain | 0.1539 | 0.1600 | −4% | −0.0114 to −0.0007 | 509 of 876 | yes |
| 4d | NDX, 109,861 gaps | | | | no failure | | yes |
| 4e | NDX, `thin-0.4`, beyond two weeks | 0.792 | 0.906 | −13% | −0.130 to −0.095 | 749 of 876 | yes |
| 4e | NDX, `thin-0.8`, beyond two weeks | 0.979 | 1.421 | −31% | −0.469 to −0.416 | 838 of 876 | yes |
| 4a | RUT, `thin-0.4`, beyond two weeks | 0.182 | 0.215 | −15% | −0.044 to −0.023 | 619 of 877 | yes |
| 4a | RUT, `thin-0.8`, beyond two weeks | 0.442 | 0.658 | −33% | −0.267 to −0.166 | 648 of 877 | yes |
| 4b | RUT, `thin-0.4`, beyond two weeks, new level | 0.182 | 0.204 | −11% | −0.027 to −0.018 | 658 of 877 | yes |
| 4b | RUT, `thin-0.8`, beyond two weeks, new level | 0.442 | 0.623 | −29% | −0.210 to −0.152 | 692 of 877 | yes |
| 4b | RUT, `thin-0.4`, beyond two weeks, own level | 0.033 | 0.054 | −38% | −0.025 to −0.017 | 703 of 877 | yes |
| 4b | RUT, `thin-0.8`, beyond two weeks, own level | 0.112 | 0.326 | −66% | −0.243 to −0.186 | 781 of 877 | yes |
| 4c | RUT, full chain | 0.0995 | 0.0943 | +5% | 0.0022 to 0.0088 | 380 of 877 | **no** |
| 4d | RUT, 74,164 gaps | | | | no failure | | yes |
| 4e | RUT, `thin-0.4`, beyond two weeks | 0.686 | 0.779 | −12% | −0.109 to −0.073 | 696 of 877 | yes |
| 4e | RUT, `thin-0.8`, beyond two weeks | 0.963 | 1.200 | −20% | −0.276 to −0.195 | 729 of 877 | yes |

From 1 July 2025 on:

| Claim | On | rays, new level | against | Change | 95% interval of the difference | Days better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4a | NDX, `thin-0.4`, beyond two weeks | 0.305 | 0.437 | −30% | −0.168 to −0.097 | 310 of 367 | yes |
| 4a | NDX, `thin-0.8`, beyond two weeks | 0.811 | 1.501 | −46% | −0.832 to −0.556 | 340 of 367 | yes |
| 4b | NDX, `thin-0.4`, beyond two weeks, new level | 0.305 | 0.453 | −33% | −0.192 to −0.107 | 338 of 367 | yes |
| 4b | NDX, `thin-0.8`, beyond two weeks, new level | 0.811 | 1.594 | −49% | −0.966 to −0.616 | 359 of 367 | yes |
| 4b | NDX, `thin-0.4`, beyond two weeks, own level | 0.101 | 0.291 | −65% | −0.249 to −0.134 | 346 of 367 | yes |
| 4b | NDX, `thin-0.8`, beyond two weeks, own level | 0.254 | 1.277 | −80% | −1.264 to −0.796 | 366 of 367 | yes |
| 4c | NDX, full chain | 0.1186 | 0.1256 | −6% | −0.0136 to −0.0011 | 212 of 367 | yes |
| 4d | NDX, 47,707 gaps | | | | no failure | | yes |
| 4e | NDX, `thin-0.4`, beyond two weeks | 0.838 | 0.975 | −14% | −0.157 to −0.117 | 318 of 367 | yes |
| 4e | NDX, `thin-0.8`, beyond two weeks | 1.019 | 1.535 | −34% | −0.553 to −0.481 | 361 of 367 | yes |
| 4a | RUT, `thin-0.4`, beyond two weeks | 0.148 | 0.191 | −22% | −0.057 to −0.030 | 261 of 367 | yes |
| 4a | RUT, `thin-0.8`, beyond two weeks | 0.371 | 0.696 | −47% | −0.415 to −0.243 | 296 of 367 | yes |
| 4b | RUT, `thin-0.4`, beyond two weeks, new level | 0.148 | 0.183 | −19% | −0.044 to −0.026 | 303 of 367 | yes |
| 4b | RUT, `thin-0.8`, beyond two weeks, new level | 0.371 | 0.660 | −44% | −0.339 to −0.244 | 340 of 367 | yes |
| 4b | RUT, `thin-0.4`, beyond two weeks, own level | 0.051 | 0.078 | −35% | −0.037 to −0.020 | 301 of 367 | yes |
| 4b | RUT, `thin-0.8`, beyond two weeks, own level | 0.145 | 0.429 | −66% | −0.341 to −0.233 | 340 of 367 | yes |
| 4c | RUT, full chain | 0.0887 | 0.0877 | +1% | −0.0015 to 0.0036 | 170 of 367 | yes |
| 4d | RUT, 32,320 gaps | | | | no failure | | yes |
| 4e | RUT, `thin-0.4`, beyond two weeks | 0.622 | 0.753 | −17% | −0.151 to −0.114 | 312 of 367 | yes |
| 4e | RUT, `thin-0.8`, beyond two weeks | 0.875 | 1.221 | −28% | −0.394 to −0.292 | 347 of 367 | yes |

In (4a) and (4c) the other rule is the usual one, in (4b) fixed strike with the same level. The errors of (4e) are in volatility points.

**With CVI** as the fit, two lines on all days fail, both on RUT: (4c), 0.1093 against 0.1042, and (4b) on `thin-0.4` with the new level, where the error is 9.9% lower instead of 10%. All other lines pass, also from July 2025 on. CVI refused 16 of its fits on NDX and none on RUT.

Secondary results:

- **Why (4c) fails.** The level is the reason and not the coordinate. With the linear level, rays and the usual rule tie on the full chain of RUT (0.0943 both), and with the new level fixed strike is as far from the quotes as rays (0.0995 both). With the hidden expiry's own level, rays are 3% better beyond two weeks. The loss comes from 2024: beyond two weeks rays with the new level are 11% worse than the usual rule in that year, 2% worse in 2023, and 1% and 4% better in 2025 and 2026.
- **By maturity.** Each cell gives rays with the new level / fixed strike with the new level / the usual rule:

| | 2–14 days | 14–60 days | 60–180 days | over 180 days |
| --- | --- | --- | --- | --- |
| NDX, full chain | 0.342 / 0.342 / 0.349 | 0.072 / 0.072 / 0.074 | 0.126 / 0.134 / 0.161 | 0.035 / 0.038 / 0.036 |
| NDX, `monthlies` | 0.637 / 0.733 / 0.960 | 0.299 / 0.382 / 0.353 | 0.042 / 0.045 / 0.041 | 0.001 / 0.001 / 0.001 |
| NDX, `thin-0.4` | 0.642 / 0.651 / 0.733 | 0.387 / 0.455 / 0.499 | 0.228 / 0.487 / 0.497 | 0.247 / 0.456 / 0.352 |
| NDX, `thin-0.8` | 1.051 / 1.043 / 1.376 | 0.774 / 1.143 / 1.359 | 0.924 / 2.135 / 2.150 | 1.030 / 2.189 / 1.742 |
| RUT, full chain | 0.172 / 0.171 / 0.159 | 0.104 / 0.104 / 0.098 | 0.053 / 0.053 / 0.053 | 0.043 / 0.045 / 0.045 |
| RUT, `monthlies` | 0.356 / 0.378 / 0.499 | 0.220 / 0.235 / 0.261 | 0.014 / 0.016 / 0.025 | 0.019 / 0.020 / 0.020 |
| RUT, `thin-0.4` | 0.371 / 0.378 / 0.392 | 0.292 / 0.311 / 0.312 | 0.071 / 0.107 / 0.127 | 0.060 / 0.072 / 0.095 |
| RUT, `thin-0.8` | 0.572 / 0.592 / 0.669 | 0.633 / 0.752 / 0.747 | 0.241 / 0.532 / 0.640 | 0.187 / 0.387 / 0.422 |

- **Year by year**, beyond two weeks: the change from the usual rule to rays with the new level, then from fixed strike to rays at that level. In 2024 there is hardly a gain on the sparse chains of RUT.

| | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- |
| NDX, full chain | −22%, +3% | −10%, +1% | −7%, −7% | −3%, −1% |
| NDX, `monthlies` | +11%, −5% | −29%, −11% | −17%, −33% | −8%, −30% |
| NDX, `thin-0.4` | −48%, −28% | −19%, −13% | −34%, −37% | −29%, −26% |
| NDX, `thin-0.8` | −63%, −50% | −39%, −28% | −46%, −49% | −54%, −53% |
| RUT, full chain | +2%, +1% | +11%, 0% | −1%, −1% | −4%, −2% |
| RUT, `monthlies` | +60%, +4% | −6%, +2% | −18%, −11% | −45%, −26% |
| RUT, `thin-0.4` | −41%, −20% | −4%, −2% | −15%, −14% | −30%, −23% |
| RUT, `thin-0.8` | −55%, −38% | −2%, −6% | −28%, −33% | −56%, −49% |

- **`monthlies`.** Beyond two weeks rays are 16% better than the usual rule on NDX (interval of the change −24% to −7%) and 17% better on RUT (−26% to −6%), and 22% and 7% better than fixed strike at the same level.
- **All rules**, beyond two weeks, with the new level except for the usual rule, and the number of gaps in which a rule has a negative density at some weight, out of 193,427 on NDX and 131,176 on RUT, both fits together. No count is made for the rules marked with a dash. The Bass model gave no price at 70 hidden expiries of NDX and 8 of RUT, and their days are left out of its means.

| Rule | NDX: full | `monthlies` | `thin-0.4` | `thin-0.8` | negative | RUT: full | `monthlies` | `thin-0.4` | `thin-0.8` | negative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the usual rule | 0.082 | 0.293 | 0.478 | 1.611 | 30 | 0.072 | 0.158 | 0.215 | 0.658 | 1 |
| `strike` | 0.077 | 0.316 | 0.464 | 1.528 | 30 | 0.075 | 0.140 | 0.204 | 0.623 | 1 |
| `rays` | 0.074 | 0.246 | 0.338 | 0.860 | 0 | 0.074 | 0.130 | 0.182 | 0.442 | 0 |
| `rays-variance` | 0.075 | 0.256 | 0.349 | 0.974 | 0 | 0.075 | 0.140 | 0.191 | 0.529 | 0 |
| `rays-log` | 0.074 | 0.253 | 0.339 | 0.829 | 0 | 0.074 | 0.126 | 0.179 | 0.407 | 0 |
| `shape` | 0.074 | 0.253 | 0.338 | 0.824 | 924 | 0.074 | 0.126 | 0.179 | 0.407 | 284 |
| `d1` | 0.074 | 0.246 | 0.344 | 0.888 | 226 | 0.074 | 0.129 | 0.182 | 0.436 | 70 |
| `d2` | 0.075 | 0.247 | 0.332 | 0.835 | 440 | 0.074 | 0.132 | 0.183 | 0.463 | 58 |
| `quantiles` | 0.076 | 0.253 | 0.420 | 1.280 | – | 0.075 | 0.128 | 0.189 | 0.531 | – |
| normal volatility along rays | 0.075 | 0.252 | 0.411 | 1.242 | – | 0.075 | 0.129 | 0.188 | 0.520 | – |
| `blend` | 0.141 | 1.276 | 1.361 | 6.354 | – | 0.100 | 0.610 | 0.800 | 3.796 | – |
| one implicit step | 0.143 | 0.694 | 1.172 | 2.837 | – | 0.104 | 0.252 | 0.544 | 1.393 | – |
| local volatility constant in time | 0.094 | 0.585 | 0.862 | 2.850 | – | 0.082 | 0.204 | 0.371 | 1.357 | – |
| Bass model | 0.119 | 0.685 | 1.158 | 3.580 | – | 0.085 | 0.223 | 0.428 | 1.521 | – |
| `library` | 0.075 | 0.301 | 0.360 | 1.054 | – | 0.074 | 0.133 | 0.188 | 0.520 | – |

- **In volatility points**, and the share of the hidden quotes whose spread contains the model price:

| Beyond two weeks | Usual rule, points | Rays, points | Usual rule, inside | Rays, inside |
| --- | --- | --- | --- | --- |
| NDX, full chain | 0.014 | 0.013 | 91% | 92% |
| NDX, `monthlies` | 0.054 | 0.040 | 79% | 82% |
| NDX, `thin-0.4` | 0.077 | 0.057 | 68% | 74% |
| NDX, `thin-0.8` | 0.259 | 0.131 | 43% | 57% |
| RUT, full chain | 0.015 | 0.016 | 93% | 93% |
| RUT, `monthlies` | 0.039 | 0.031 | 89% | 90% |
| RUT, `thin-0.4` | 0.050 | 0.041 | 81% | 86% |
| RUT, `thin-0.8` | 0.168 | 0.099 | 58% | 69% |

- **The prediction of the second round** holds beyond 60 days, where g is below 3/2 and rays are much better. It is wrong on RUT from 14 to 60 days: g is above 3/2, and rays are better all the same. Within two weeks the two rules are within 3% of each other on both indexes. The change is from fixed strike to rays, both with the new level:

| | 2–14 days | 14–60 days | 60–180 days | over 180 days |
| --- | --- | --- | --- | --- |
| g on NDX, with its 95% interval | 1.50 (1.46 to 1.55) | 1.39 (1.36 to 1.43) | 1.17 (1.14 to 1.20) | 0.98 (0.95 to 1.01) |
| change on `thin-0.4`, `thin-0.8` | −1%, +1% | −15%, −32% | −53%, −57% | −46%, −53% |
| g on RUT, with its 95% interval | 1.66 (1.58 to 1.75) | 1.59 (1.50 to 1.69) | 1.31 (1.24 to 1.39) | 1.23 (1.19 to 1.27) |
| change on `thin-0.4`, `thin-0.8` | −2%, −3% | −6%, −16% | −33%, −55% | −16%, −52% |

## Fifth round: single stocks

Fixed on 25 December 2026, before any option quote of its days was requested. It replaces the plan for single stocks that stood under "Later parts, not run yet". The names are fewer and chosen by their traded value, and the days of the announcements come from a public calendar and from press releases instead of the companies' filings. The code is in `collect/theta_stock.py` and `benchmark/stocks.py`.

**Question.** Does the gain show between the expiries that single stocks really have, before an announcement of results and on ordinary days? Their first expiries are a week apart, so each is two to three times as far away as the one before it.

### Names and announcements

**Names.** The members of the S&P 500 or the Nasdaq-100 on 1 June 2023 that

- had no ex-dividend day from 1 June 2023 to 31 December 2025, so that their calls are worth European ones,
- had an option expiry in every week of that time,
- and, among these, had the largest traded value in May 2023 (mean over the days of close times volume): the first 20.

They are, in this order, TSLA, AMD, AMZN, NFLX, ADBE, PANW, BRK.B, ABNB, BA, NOW, FSLR, ON, PDD, ANET, MELI, ULTA, CMG, ENPH, CRWD and LULU. All other members with a traded value as large as that of LULU had an ex-dividend day. Yahoo no longer has the prices of 33 members. By ThetaData's daily prices of June 2023, only ATVI among them comes close to LULU, with 551 million dollars a day against 553 million in May, and it has no expiry in 103 of the 136 weeks, because it was bought in October 2023. The last expiry that we use is 6 March 2026, and up to today none of the names has paid a dividend.

**Announcements.** The 20 names published quarterly results 202 times from June 2023 to December 2025. The day, and whether they came before the open or after the close, are from Yahoo's calendar. In 193 cases the first session after them has the largest volume of the five sessions around it. The companies' own releases settled the other nine.

**The pilot.** An earlier trial has already used 43 announcements of 13 names (AMZN, NVDA, META, GOOGL, TSLA, NFLX, AMD, PLTR, COIN, SNAP, ROKU, SMCI and CRWD) and 32 windows of ordinary days. Twenty-one of these announcements are among the 202. They are left out with both their windows, and with them all ten of AMZN. That leaves 181 announcements of 19 names, in 76 different weeks (`data/announcements.csv`): 40 before the open and 141 after the close.

### Data

**Windows.** Two for each announcement:

- *before*: the last ten closes before it, 1,790 in all;
- *ordinary*: three closes from the 15th calendar day after it, 540 in all.

Days with an early close are left out, and so are expiries on or after the day of the next announcement.

**Quotes.** Calls only, at all strikes, from ThetaData's end-of-day report, and the closing price of the stock from Yahoo. The forward comes from put-call parity at the strikes within 3% of that price, or within 6% or 12% if fewer than four there have two-sided quotes of both options. Before that, the value of early exercise is taken off the puts, from a binomial tree. In the rehearsal below it was a median of 0.31 half-spreads at these strikes; the 0.01 to 0.07 of the earlier plan were for puts out of the money only. The discount comes from the effective federal funds rate. We keep the expiries of 2 to 70 days that have a forward and at least 6 usable quotes.

**Fit and clock.** `fit_lscw` in the trading time of the first round. Two checks repeat everything:

- `fit_cvi` on the same calls;
- `fit_lscw` on the options out of the money (`lscw-otm`): puts below the closing price and calls above it, the puts without their value of early exercise. A call at a low strike is in the money and has a wide spread, so with calls alone an error there counts little.

### Designs, rules and errors

**Designs.** With the expiries after the announcement, on ordinary days all of them:

- *next*: hide the second one;
- *ends*: fit only the first and the last one, and hide those between;
- *across*, before announcements only: fit the last expiry before the announcement and the last one after it, and hide the others after it.

*next* and *ends* take the last four closes before an announcement. *across* takes all ten, because an expiry seldom falls between the last four closes and the announcement: it would be left with 42 announcements of nine names. By the lists of expirations there are 718 closes before announcements and 540 ordinary ones for *next* and for *ends*, and 1,021 closes before 180 announcements for *across*.

**Rules.** Those of `rules.py`. In *across* there is one more, fixed strike after the event is taken out. The variance of the event is the jump in the at-the-money term structure that is left when the rest grows linearly in trading time. It is removed before the interpolation and added back for dates after the announcement. In the other two designs this rule would be fixed strike itself.

**Error.** As in the other rounds, with the hidden expiry's own level only, since no clock knows the size of an event: the mean over the hidden quotes of a close, then over closes.

### Claims

For *next* and *ends*, before announcements and on ordinary days, one test each, with LSCW: the mean error of rays is at least 10% below that of fixed strike, and the 95% interval of the difference is below zero. The intervals resample whole weeks of announcements, since many companies report in the same week. (The earlier plan resampled single announcements.)

For *across* there is no claim. In the pilot, which used the options out of the money, the two rules tied there, rays being better near the money and worse beyond two standard deviations.

As before, every line stands alone, we report every line, passed or not, and the rule does not change afterwards.

**Secondary results**, without a pass rule: *across*; all rules; the errors by region of strikes and by name, and in volatility points; the share of quotes whose spread contains the model price; the condition of the theorem and negative densities on every pair of neighbors; the four claims with the two checks.

### A rehearsal

Before this text was published, the code ran on 272 closes around the 21 announcements that are left out. The first two designs, the 10% and the four claims stood in the earlier plan and did not change after the rehearsal. Errors in half-spreads, with the hidden expiry's own level:

| Window | Design | Calls: rays | strike | change | Out of the money: rays | strike | change |
|---|---|---|---|---|---|---|---|
| before | *next* | 0.200 | 0.231 | −13% [−23%, −6%] | 0.384 | 0.464 | −17% [−25%, −9%] |
| before | *ends* | 0.305 | 0.361 | −16% [−28%, −1%] | 0.623 | 0.833 | −25% [−31%, −20%] |
| ordinary | *next* | 0.075 | 0.107 | −30% [−49%, −4%] | 0.230 | 0.335 | −31% [−50%, −5%] |
| ordinary | *ends* | 0.214 | 0.341 | −37% [−56%, −10%] | 0.445 | 0.878 | −49% [−61%, −35%] |
| before | *across* | 0.330 | 0.571 | −42% [−57%, −22%] | 1.301 | 1.389 | −6% [−16%, +4%] |

- **One thing was added after it**, the check with the options out of the money. The first run had calls only. In *across* they put rays far ahead, while the pilot had seen a tie. With the options out of the money the tie is back, and rays are again worse in the far wing.
- **With CVI** the two claims on ordinary days would fail there: the averages are 22% and 27% lower, but the intervals contain zero.
- **The condition of the theorem** failed on 3 of the 3,021 pairs of neighbors, all with CVI: smiles of NFLX with two or three days to the first expiry, far beyond the quotes. No average along rays had a negative density on any pair.

## Results of the fifth round

Run on 25 December 2026, from 20:27 to 20:34, at commit e11a1db. The quotes arrived between 14:20 and 14:49, after this round was pushed (af97a6c, 13:51:56). Every close of the plan has a file, 1,790 before announcements and 540 on ordinary days. A run at 20:02 had lost two closes before announcements by an error in the program (deviation 8). *next* and *ends* have 718 closes before announcements, *across* has 1,013. In all, 2,206 closes of 19 names around 181 announcements are scored, with 7 expiries each on average. No LSCW fit failed.

**All four claims pass. Before announcements the gain comes mostly from one name, TSLA.**

| On | rays | fixed strike | Change | 95% interval of the difference | Closes | Announcements better | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| before results, *next* | 0.0637 | 0.0728 | −12% | −0.0168 to −0.0033 | 718 | 116 of 181 | yes |
| before results, *ends* | 0.0922 | 0.1192 | −23% | −0.0492 to −0.0094 | 718 | 132 of 181 | yes |
| ordinary days, *next* | 0.0435 | 0.0562 | −23% | −0.0192 to −0.0069 | 540 | 91 of 181 | yes |
| ordinary days, *ends* | 0.0865 | 0.1414 | −39% | −0.0752 to −0.0352 | 540 | 125 of 181 | yes |

An announcement counts as better if rays have the smaller error on the mean of its closes. In *next* the two errors are equal at 17 announcements before results and at 24 on ordinary days, nearly always because both are zero.

**With the two checks** all four pass as well. The brackets are 95% intervals of the change. CVI refused 5 fits, on 3 closes.

| On | CVI: rays | strike | change | Passes | Out of the money: rays | strike | change | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| before results, *next* | 0.0582 | 0.0661 | −12% [−18%, −5%] | yes | 0.1248 | 0.1480 | −16% [−24%, −7%] | yes |
| before results, *ends* | 0.0866 | 0.1129 | −23% [−32%, −11%] | yes | 0.1709 | 0.2312 | −26% [−34%, −16%] | yes |
| ordinary days, *next* | 0.0439 | 0.0575 | −24% [−31%, −17%] | yes | 0.1003 | 0.1244 | −19% [−27%, −10%] | yes |
| ordinary days, *ends* | 0.0899 | 0.1408 | −36% [−45%, −27%] | yes | 0.1708 | 0.2714 | −37% [−44%, −28%] | yes |

Secondary results, with LSCW on calls unless stated:

- **By name.** Each cell is the change from fixed strike to rays. Rays are better for 17 and 18 of the 19 names before announcements, and for 16 and 17 on ordinary days. But the gains differ much in size:

| | before, *next* | before, *ends* | ordinary, *next* | ordinary, *ends* | before, *across* |
| --- | --- | --- | --- | --- | --- |
| TSLA | −36% | −52% | −46% | −49% | −13% |
| AMD | −2% | −6% | −53% | −75% | −64% |
| NFLX | −14% | −21% | −10% | +7% | +40% |
| ADBE | −12% | −7% | −12% | −16% | +27% |
| PANW | −9% | −7% | −8% | −12% | −16% |
| BRK.B | −2% | −33% | −29% | −59% | −57% |
| ABNB | −1% | −2% | 0% | −8% | −16% |
| BA | +6% | −6% | −11% | −30% | −26% |
| NOW | −4% | −5% | −39% | −41% | −37% |
| FSLR | +11% | −18% | −3% | −22% | −35% |
| ON | −1% | −2% | −14% | −27% | −4% |
| PDD | −2% | −5% | +18% | −6% | −14% |
| ANET | −1% | −4% | −32% | −34% | −16% |
| MELI | −8% | +11% | +14% | −29% | +3% |
| ULTA | −2% | −3% | +2% | −12% | +45% |
| CMG | 0% | −4% | −3% | −26% | −17% |
| ENPH | −10% | −6% | −53% | −47% | −24% |
| CRWD | −4% | −6% | −8% | −34% | −39% |
| LULU | −8% | −12% | −3% | +9% | +33% |

- **Without TSLA.** This was not announced; we computed it after we had seen the table by name. Before announcements the gain is then 5% for *next* and 7% for *ends*, with intervals below zero, and neither would reach the 10% of the claims. The same holds for *next* with either check, and for *ends* with CVI (8%), but not with the options out of the money (13%). On ordinary days the gains are 17% and 36%, and both claims would pass.
- ***across*** has no claim. Rays are 20% better on calls (0.130 against 0.163) and 10% better with the options out of the money (0.326 against 0.365), both with intervals below zero. The pilot had seen a tie. Beyond 2.5 standard deviations rays are 39% worse there with the options out of the money. Fixed strike after the event is taken out is much worse than fixed strike itself.
- **By region of strikes**, the change with its 95% interval:

| | up to 1 sd | 1 to 2.5 sd | beyond 2.5 sd |
| --- | --- | --- | --- |
| before results, *next* | −3% [−6%, 0%] | −17% [−26%, −7%] | −17% [−24%, −8%] |
| before results, *ends* | −13% [−21%, −5%] | −25% [−35%, −10%] | −30% [−38%, −15%] |
| ordinary days, *next* | −7% [−14%, −2%] | −35% [−46%, −23%] | −11% [−31%, +9%] |
| ordinary days, *ends* | −21% [−29%, −12%] | −46% [−55%, −35%] | −28% [−43%, −10%] |
| before results, *across* | −4% [−17%, +10%] | −33% [−46%, −19%] | +17% [−15%, +55%] |
| before results, *next*, out of the money | −4% [−7%, −1%] | −19% [−29%, −8%] | −18% [−27%, −6%] |
| before results, *ends*, out of the money | −15% [−22%, −9%] | −28% [−37%, −17%] | −26% [−36%, −13%] |
| ordinary days, *next*, out of the money | −6% [−12%, −2%] | −28% [−38%, −17%] | −6% [−19%, +10%] |
| ordinary days, *ends*, out of the money | −16% [−23%, −10%] | −44% [−51%, −36%] | −18% [−35%, +3%] |
| before results, *across*, out of the money | −2% [−11%, +8%] | −20% [−27%, −13%] | +39% [+21%, +59%] |

- **All rules**, on the closes that each rule can price, and the number of pairs of neighbors on which it has a negative density at some weight, out of 8,617 with LSCW, 8,603 with CVI and 8,612 with the options out of the money. Before announcements, four rules have a smaller error than `rays` both in *next* and in *ends*, by 2% to 12%: `rays-variance`, `d1`, `quantiles` and normal volatility along rays. The last two are 52% and 53% worse than `rays` for *ends* on ordinary days. We do not switch.

| Rule | before, *next* | before, *ends* | ordinary, *next* | ordinary, *ends* | before, *across* | negative: LSCW | CVI | out of the money |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rays` | 0.064 | 0.092 | 0.043 | 0.087 | 0.130 | 0 | 0 | 0 |
| `strike` | 0.073 | 0.119 | 0.056 | 0.141 | 0.163 | 13 | 0 | 0 |
| `strike` without the event | – | – | – | – | 0.318 | – | – | – |
| `rays-variance` | 0.061 | 0.083 | 0.043 | 0.093 | 0.139 | 0 | 0 | 0 |
| `rays-log` | 0.069 | 0.107 | 0.045 | 0.086 | 0.125 | 0 | 0 | 0 |
| `shape` | 0.070 | 0.108 | 0.045 | 0.086 | 0.126 | 1 | 1 | 1 |
| `d1` | 0.063 | 0.087 | 0.043 | 0.084 | 0.136 | 307 | 44 | 307 |
| `d2` | 0.065 | 0.098 | 0.044 | 0.091 | 0.128 | 425 | 14 | 360 |
| `quantiles` | 0.060 | 0.081 | 0.046 | 0.132 | 0.224 | – | – | – |
| normal volatility along rays | 0.059 | 0.082 | 0.046 | 0.133 | 0.223 | – | – | – |
| `blend` | 0.123 | 0.518 | 0.521 | 1.999 | 2.072 | – | – | – |
| one implicit step | 0.118 | 0.216 | 0.177 | 0.246 | 0.180 | – | – | – |
| local volatility constant in time | 0.082 | 0.180 | 0.145 | 0.325 | 0.280 | – | – | – |
| Bass model | 0.069 | 0.142 | 0.112 | 0.255 | 0.214 | – | – | – |

- **In volatility points**, and the share of the hidden quotes whose spread contains the model price:

| | Fixed strike, points | Rays, points | Fixed strike, inside | Rays, inside |
| --- | --- | --- | --- | --- |
| before results, *next* | 0.099 | 0.092 | 92.6% | 92.9% |
| before results, *ends* | 0.157 | 0.135 | 90.6% | 91.4% |
| ordinary days, *next* | 0.082 | 0.066 | 93.8% | 95.0% |
| ordinary days, *ends* | 0.178 | 0.104 | 89.2% | 92.0% |
| before results, *across* | 0.196 | 0.167 | 87.9% | 89.5% |

- **The condition of the theorem** holds on every pair with LSCW, on calls and on the options out of the money: the largest V² − kVV′ is 2.5. With CVI it fails on 11 of 8,603 pairs, of TSLA, NFLX, ADBE, PANW and ANET, where it reaches 25 to 986, far beyond the quotes: on the quoted rays it is at most 0.7. No average along rays has a negative density or a calendar violation on any pair, these eleven included.

## What the choice of rule is worth in money

For every day of `spx-2023-24`, on the full chain and on `thin-0.4`, at every hidden date and for each rule, with both levels of the second round:

- a digital call at −1, 0 and 1 standard deviations;
- a variance swap, from the strip of out-of-the-money options;
- an at-the-money call that starts at the hidden date and ends at the next kept expiry, priced under the local volatility of the rule's surface;
- that local volatility itself, at 0, ±1 and ±2 standard deviations.

We report the differences between rules in volatility points, and as a share of the bid-ask spread of the same product: the tightest call spread around the strike for a digital, the strip's own spreads for a variance swap, the nearest at-the-money options for the rest. For the first two products the hidden quotes also give the market's value, so we report which rule comes closer. This part describes; it has no pass rule.

Fixed on 25 December 2026, before the run, with the code (`rules_money.py`) tried on one day of 2024:

- the same is done for `spx-2026`, the data of the second round;
- the digital is a call spread between the two quoted strikes around the level, and every rule prices this same spread; the variance swap is the strip of the quoted strikes, for the market and for every rule;
- the call that starts at the hidden date is priced for `rays`, `strike` and `blend` only, because it needs the whole surface up to the next kept expiry; its local volatility is that of a Markov chain that has the surface's option prices at 421 strikes and 33 dates;
- results are given for hidden dates more than two weeks away, as means over days.

### Results

Run on 25 December 2026, from 01:04 to 01:33, at commit 66dc8ed, on the days of the main evaluation (deviation 4). Every number below is a mean over days, for hidden dates more than two weeks away: 5,719 and 7,599 on the full chain and on `thin-0.4` for `spx-2023-24`, and 3,609 and 4,838 for `spx-2026`. None of the three rules that price the forward start had a negative density on its grid.

**A product that pays on one hidden date hardly depends on the rule, not even on the sparse chain. A call that starts on that date does there, by about one half-spread, and the local volatility by 1.5 to 6 half-spreads.**

Each cell gives `spx-2023-24` / `spx-2026`, in percentage points: of probability for a digital, of volatility for the rest. The differences are between rays with the new level and another rule: the usual one (the mean size, then the mean of rays minus the usual rule), fixed strike with the new level, and the average of call prices with the new level (mean sizes).

On the full chain:

| Product | Half-spread | Usual rule, size | Usual rule, mean | Fixed strike, size | Call prices, size |
| --- | --- | --- | --- | --- | --- |
| Digital at −1 sd | 20.00 / 19.96 | 0.01 / 0.01 | +0.01 / +0.01 | 0.01 / 0.00 | 0.02 / 0.02 |
| Digital at the money | 33.80 / 53.03 | 0.02 / 0.02 | +0.02 / +0.02 | 0.02 / 0.02 | 0.01 / 0.01 |
| Digital at +1 sd | 6.41 / 7.62 | 0.02 / 0.02 | −0.02 / −0.02 | 0.01 / 0.01 | 0.02 / 0.02 |
| Variance swap | 0.42 / 0.35 | 0.01 / 0.00 | 0.00 / 0.00 | 0.01 / 0.01 | 0.03 / 0.03 |
| Forward start | 0.18 / 0.17 | 0.06 / 0.05 | +0.04 / +0.03 | 0.01 / 0.01 | 0.13 / 0.15 |
| Local volatility at −2 sd | 0.18 / 0.17 | 0.10 / 0.13 | −0.05 / −0.10 | 0.11 / 0.15 | 0.32 / 0.36 |
| Local volatility at −1 sd | 0.18 / 0.17 | 0.07 / 0.08 | +0.01 / +0.04 | 0.08 / 0.10 | 0.11 / 0.11 |
| Local volatility at the money | 0.18 / 0.17 | 0.04 / 0.04 | −0.01 / 0.00 | 0.00 / 0.01 | 0.02 / 0.02 |
| Local volatility at +1 sd | 0.18 / 0.17 | 0.06 / 0.07 | −0.01 / −0.01 | 0.04 / 0.05 | 0.18 / 0.21 |
| Local volatility at +2 sd | 0.18 / 0.17 | 0.14 / 0.29 | +0.02 / +0.07 | 0.12 / 0.27 | 0.45 / 0.67 |

On `thin-0.4`:

| Product | Half-spread | Usual rule, size | Usual rule, mean | Fixed strike, size | Call prices, size |
| --- | --- | --- | --- | --- | --- |
| Digital at −1 sd | 19.30 / 20.23 | 0.15 / 0.14 | +0.13 / +0.13 | 0.06 / 0.06 | 0.37 / 0.30 |
| Digital at the money | 32.88 / 52.92 | 0.30 / 0.30 | +0.30 / +0.30 | 0.31 / 0.30 | 0.18 / 0.10 |
| Digital at +1 sd | 6.44 / 7.35 | 0.30 / 0.25 | −0.28 / −0.23 | 0.13 / 0.11 | 0.25 / 0.27 |
| Variance swap | 0.40 / 0.35 | 0.07 / 0.09 | +0.01 / +0.05 | 0.12 / 0.14 | 0.42 / 0.47 |
| Forward start | 0.16 / 0.18 | 0.18 / 0.19 | +0.12 / +0.08 | 0.05 / 0.07 | 0.52 / 0.59 |
| Local volatility at −2 sd | 0.16 / 0.18 | 0.47 / 0.62 | −0.14 / −0.20 | 0.59 / 0.81 | 2.29 / 2.41 |
| Local volatility at −1 sd | 0.16 / 0.18 | 0.41 / 0.53 | +0.16 / +0.34 | 0.43 / 0.59 | 0.62 / 0.61 |
| Local volatility at the money | 0.16 / 0.18 | 0.25 / 0.26 | −0.09 / −0.07 | 0.05 / 0.05 | 0.32 / 0.34 |
| Local volatility at +1 sd | 0.16 / 0.18 | 0.37 / 0.41 | −0.16 / −0.19 | 0.22 / 0.27 | 1.17 / 1.49 |
| Local volatility at +2 sd | 0.16 / 0.18 | 0.78 / 1.12 | −0.16 / +0.01 | 0.62 / 0.98 | 3.16 / 4.13 |

- **The forward start** differs by more than one half-spread at 52% / 62% of the hidden dates of the sparse chain, and at 18% / 22% on the full one. Most of the difference comes from the level: with the same level, fixed strike differs from rays by about a third as much on the sparse chain, and a fifth on the full one.
- **The local volatility** at the money also differs because of the level. Away from the money the coordinate alone makes a difference of 0.2 to 1 points on the sparse chain.
- **The digital's spread** is wide because the two strikes are neighbors. The differences between rules are small in themselves, at most 0.3 points of probability.
- **Distance to the market.** On the sparse chain rays are closer than the usual rule for all three digitals. For the variance swap the two are equally close, and on the full chain every distance is the same to within 0.01. A few quotes dominate these means: the median distance of a digital on the full chain is 0.1 to 0.5 for every range of maturities. The other two products have no market price, so nothing here says which rule is right for them.

| On `thin-0.4` | Usual rule | Rays, new level | Days on which rays are closer | 95% interval of the difference |
| --- | --- | --- | --- | --- |
| Digital at −1 sd | 0.716 / 2.324 | 0.683 / 2.297 | 296 of 393 / 180 of 242 | −0.039 to −0.027 / −0.033 to −0.021 |
| Digital at the money | 1.174 / 1.566 | 1.093 / 1.469 | 325 of 393 / 221 of 242 | −0.089 to −0.071 / −0.108 to −0.087 |
| Digital at +1 sd | 0.621 / 0.628 | 0.511 / 0.580 | 331 of 393 / 177 of 242 | −0.128 to −0.094 / −0.065 to −0.031 |
| Variance swap | 0.180 / 0.143 | 0.178 / 0.134 | 177 of 393 / 109 of 242 | −0.009 to 0.003 / −0.020 to 0.003 |

## The run of everything at one commit

Deviation 5 announces it. It ran on 25 December 2026, from 14:08 to 15:20, for all data sets of rounds one to four, and from 20:02 to 20:09 for the single stocks. The commits are e8fb3e2, 9bda73f and ffb694f, which differ only in rows of `data/manifest.csv`.

- **The claims of rounds one to three come out as reported above.** Every outcome is the same. With LSCW every error, change and interval agrees with the stored one to 1e-7, and so does every single row of errors. One thing differs: claims (c), (2d) and (3d) now cover more pairs of smiles on the coins, because all chains are fitted under both clocks. For claim (3d) these are 40,624 pairs instead of 26,299 on BTC and 39,462 instead of 25,570 on ETH, again without a failure.
- **With CVI** every outcome is the same too, and two counts of days change by one. The program is not the reason for the differences, see "Reproducibility".
- **SPX from July to December 2025** (`spx-test`), beyond two weeks: rays with the new level are 43% better than the usual rule on `thin-0.4` (0.297 against 0.521) and 53% better on `thin-0.8` (1.205 against 2.553), and 53% and 60% better than fixed strike at the same level. On the full chain the errors are 0.0565 and 0.0588. All claims of the second round would pass there. Claim (a) of the first round would fail, as it did in 2023–24: with the linear level the gains are 2% and 6%.
- **Negative densities.** For each rule, the number of pairs of neighboring smiles on which its average has a negative density at some weight, for both fits and all chains, on the coins under both clocks. `rays` and `rays-variance` have none anywhere. The condition of the theorem holds on every pair, with room to spare: it asks for V² − kVV′ ≤ 24, up to the last ray on which one of the two smiles is not straight. The single stocks are in the results of the fifth round.

| Data | Pairs | `strike` | `rays-log` | `shape` | `d1` | `d2` | Largest V² − kVV′: LSCW | CVI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `spx-dev` | 30,914 | 7 | 0 | 211 | 17 | 30 | 2.1 | 2.8 |
| `spx-2023-24` | 102,463 | 25 | 0 | 681 | 60 | 222 | 2.2 | 3.8 |
| `spx-2026` | 64,586 | 39 | 0 | 1,242 | 56 | 144 | 2.6 | 5.8 |
| `spx-test` | 33,645 | 2 | 0 | 192 | 33 | 115 | 2.2 | 1.8 |
| `btc-2022-24` | 81,146 | 2 | 0 | 4 | 233 | 1,380 | 3.6 | 4.1 |
| `eth-2022-24` | 78,358 | 0 | 6 | 2 | 386 | 1,341 | 4.8 | 6.2 |
| `btc-test` | 14,932 | 2 | 0 | 12 | 37 | 124 | 1.4 | 1.6 |
| `eth-test` | 15,088 | 0 | 0 | 0 | 30 | 62 | 1.1 | 1.5 |
| `crypto-dev` | 1,904 | 0 | 0 | 0 | 8 | 22 | 2.4 | 1.4 |
| `ndx` | 193,427 | 30 | 0 | 924 | 226 | 440 | 4.6 | 5.4 |
| `rut` | 131,176 | 1 | 0 | 284 | 70 | 58 | 2.6 | 2.0 |
| all | 747,639 | 108 | 6 | 3,552 | 1,156 | 3,938 | 4.8 | 6.2 |

## The final run

On 26 December 2026 everything ran once more, with the forwards corrected: all data sets of rounds one to four, `spx-test`, the single stocks, and the prices in money. **These are the numbers of the paper.** The runs are those of commit 0da45ee. The smiles of points 13 to 15 below were fitted again at 4665802, and the tables were made at 22b9159. The tag `paper-evidence-2026-12-26` has the three commits. The two later commits add reports and do not change how anything is scored. The result files were written between 02:22 and 04:17, local time. Point 16 came after that: the smiles of the indexes and coins were fitted once more at 2a4a597, between 05:09 and 05:32. This gave every number of points 13 to 15 again without a change. The paper now takes its tables from c75dc31, and nothing in them changed but the new table of point 16. The tag `paper-evidence-2026-12-26-falls` has both commits. On 27 December 2026 the numbers of the paper were written once more from the same results, with the tables of point 17 (tag `paper-evidence-2026-12-27-sets`). No other number changed.

**What stays as it was.** The old results of the rounds, of the money part and of the run at one commit stay in the text above. They record what was known at the time. The claims, the predictions, the points below and the deviations are not changed either, and nothing in this section carries a claim.

**What changed in the preparation of the quotes.** The correction came with #13. The rules, their levels, the clocks, the chains and the settings of the two fits are the same. The library that fits the smiles is the one of commit 0da45ee, a later version than in the runs before.

- **The forward and the discount of an expiry.** They come from a robust line through call less put. It now uses all strikes within 12% of the spot, weighted by the spreads, and needs at least three pairs. Before, it used the narrowest of the bands of 3%, 6% and 12% that had four strikes. At long expiries this left the slope, which is the discount, to a few wide quotes. On the coins two pairs were enough.
- **Pairs that do not count.** A pair of a call and a put is left out if their two spreads add up to more than 5% of the spot. A discount counts only if it implies a rate between about 0 and 10%. Before, it had to lie between 0.5 and 1.05.
- **Expiries beyond the last one with a forward.** The carry and the rate from today to that expiry continue. Before, the forward and the discount stayed at their last values.
- **An ask that says nothing.** An ask at or above the most that an option can be worth, the spot for a call and the strike for a put, is no quote.
- **SPX records at strikes that no contract has** are left out, as deviation 10 announced.
- **Single stocks** get their forwards in another way, which did not change.

**How much the errors moved.** Mean errors beyond two weeks with LSCW, before → after, for the usual rule and for `rays` with the level a power of time. *Before* is the run at the tag `paper-evidence-2026-12-25-final`. It had no chain `cycle`, and the coins have no `monthlies`.

| Data | Rule | one-out | monthlies | thin-0.4 | thin-0.8 |
|---|---|---|---|---|---|
| `spx-2026` | usual | 0.018 → 0.014 | 0.282 → 0.279 | 0.604 → 0.595 | 2.987 → 2.987 |
| `spx-2026` | `rays` | 0.016 → 0.013 | 0.178 → 0.175 | 0.307 → 0.300 | 1.082 → 1.080 |
| `spx-2023-24` | usual | 0.056 → 0.049 | 0.313 → 0.312 | 0.633 → 0.604 | 2.542 → 2.503 |
| `spx-2023-24` | `rays` | 0.053 → 0.048 | 0.289 → 0.288 | 0.404 → 0.384 | 1.154 → 1.131 |
| `ndx` | usual | 0.082 → 0.066 | 0.293 → 0.288 | 0.478 → 0.464 | 1.611 → 1.583 |
| `ndx` | `rays` | 0.074 → 0.059 | 0.246 → 0.241 | 0.338 → 0.328 | 0.860 → 0.842 |
| `rut` | usual | 0.072 → 0.058 | 0.158 → 0.153 | 0.215 → 0.204 | 0.658 → 0.645 |
| `rut` | `rays` | 0.074 → 0.061 | 0.130 → 0.126 | 0.182 → 0.172 | 0.442 → 0.433 |
| `btc-2022-24` | usual | 0.854 → 0.853 | – | 0.839 → 0.839 | 2.159 → 2.159 |
| `btc-2022-24` | `rays` | 0.504 → 0.503 | – | 0.561 → 0.560 | 1.059 → 1.060 |
| `eth-2022-24` | usual | 0.828 → 0.808 | – | 0.862 → 0.811 | 2.287 → 2.239 |
| `eth-2022-24` | `rays` | 0.550 → 0.539 | – | 0.621 → 0.593 | 1.249 → 1.231 |
| `spx-dev` | usual | 0.010 → 0.009 | 0.193 → 0.192 | 0.330 → 0.328 | 1.819 → 1.818 |
| `spx-dev` | `rays` | 0.008 → 0.007 | 0.109 → 0.109 | 0.164 → 0.163 | 0.828 → 0.826 |
| `spx-test` | usual | 0.016 → 0.015 | 0.283 → 0.282 | 0.521 → 0.519 | 2.553 → 2.551 |
| `spx-test` | `rays` | 0.015 → 0.015 | 0.205 → 0.204 | 0.297 → 0.296 | 1.204 → 1.205 |
| `btc-test` | usual | 1.363 → 1.363 | – | 1.656 → 1.655 | 4.102 → 4.101 |
| `btc-test` | `rays` | 0.566 → 0.566 | – | 0.627 → 0.627 | 1.153 → 1.153 |
| `eth-test` | usual | 0.184 → 0.184 | – | 0.218 → 0.218 | 0.719 → 0.719 |
| `eth-test` | `rays` | 0.125 → 0.125 | – | 0.142 → 0.142 | 0.370 → 0.370 |

- The largest move of a mean in the table is 0.050 for the usual rule and 0.027 for `rays`, both on `eth-2022-24` with `thin-0.4`. The largest move of the change from the usual rule to `rays` is 2.9 percentage points, on `spx-2023-24` with `one-out`.
- The largest move of a single day is 26.5 half-spreads for the usual rule and 15.9 for `rays`, on `eth-2022-24`. On the other data sets it is 5.1 and 4.9.
- On `spx-2023-24` a part of the move comes from the records of deviation 10 and not from the forwards.
- On the single stocks no mean of `rays` or `strike` with the hidden expiry's level moves by more than 0.0002. Their forwards are the same, so this is what the later library does.
- In the part on money, the largest move of a mean error of the usual rule or of `rays` is 0.021.

**The claims.** We compared every line of the claims of the five rounds with the outcome given above, those on data already used included.

- **With LSCW no outcome differs.** There are 115 lines in rounds one to four, and four claims in the fifth. The seven lines that failed in the results of the rounds still fail: (a) on `spx-2023-24` with both sparse chains, (3a) within two weeks and (3c) on the full chain of both coins, and (4c) on RUT, there with 0.0902 for `rays` against 0.0850 for `strike`. The lines that count pairs of smiles, such as (4d), now cover the chains `cycle` too: 117,706 pairs on NDX and 76,780 on RUT, without a failure.
- **With CVI one outcome differs.** (4b) on RUT, `thin-0.4`, with the level of the second round, now passes: 0.1862 against 0.2076, which is 10.3% lower. Before it was 9.9%, just short of the 10% that the claim asks for. So with CVI only (4c) on RUT fails in the fourth round, with 0.1005 against 0.0954. This was and is a secondary result.
- **The fifth round.** All four claims pass, and so do both checks, with CVI and with the options out of the money.
- **The theorem's condition** holds on every pair of every data set, the single stocks with CVI included. There it failed on 11 pairs before. The library now refuses the fits of eight of them, and the other three satisfy it.

**What the text elsewhere announces.**

- Deviation 10 says that the next run of everything uses the filter. This run does.
- The introduction of the next section, deviation 10 and "Reproducibility" say that the published numbers stay those of the tag. This was written before the run. The numbers of the tag remain available under it, but the paper now uses those of this run.
- Points 5 to 9 below were defined when little or nothing of them had been scored. This run has `greater`, `monthly`, `cycle`, the local volatility and the intervals on all their data. As point 11 says, it leaves out `library`.

## Additions after a review

Decided on 25 December 2026, when every result above was known, after a critical reading of the paper had found gaps in the evidence. **These are additions made after the results.** The reader had also computed most of the numbers asked for here on a part of the days, so even their direction was known before this text and its code were written. Nothing here is a claim, and nothing has a pass rule. The rule under test, its level, the fit, the clocks, the chains and the errors are those of the rounds, and nothing is chosen after a result. The published numbers stay those of the tag `paper-evidence-2026-12-25-final`.

1. **One more rule, `white`.** White (2012, *Local Volatility*, Section 3.1) interpolates log V² at equal k/√t in log t, with a natural cubic spline through four expiries. We score the linear version between the two neighbors. With s = log(t/T₀)/log(T₁/T₀), it is log V_t(k)² = (1 − s) log V₀(k√(T₀/t))² + s log V₁(k√(T₁/t))², where all times are those of the clock that the data set uses. At the money this is the level of the second round, a power of time, so it differs from rays in the coordinate and in the function that is averaged only. For the other two levels, s is the weight that gives them, and the times stay those of the clock. White notes that the method can admit calendar arbitrage. So between all neighbors, and over all weights, we look for a negative density and for a total variance that falls in time at a fixed strike, which is calendar arbitrage. Of the other rules only `shape` can have the latter at a level that increases, and it is checked as well.
2. **The levels of a clock on single stocks.** The fifth round gave every rule the volatility at the money of the hidden expiry, which nobody has in practice. The same rules, designs and windows are scored with the level that is linear in trading time and with the power of it too.
3. **The distance to the mid.** The error of a quote is zero inside its spread. Next to it we give the distance of the model price to the mid price, in the same half-spreads, for the usual rule, `strike`, `rays`, `shape` and `white`.
4. **Distinct pairs, and the size of a violation.** The counts of negative densities above count two expiries of one day again for each fit, clock and chain in which they are neighbors. We also count each pair of expiries of a snapshot once, and those whose least value is below −0.001 and below −0.01. For a density the value is Durrleman's g, which is near 1 for a flat smile. For a total variance that falls in time it is the least d log V² / d log U² at a fixed strike, where U² is the time for `white` and V(0)² for `shape`. A violation is inside the quotes if both strikes that are averaged there lie between the quotes of their smiles.

5. **One more rule, `greater`.** V = max(V₀, λV₁) at equal strike, with the λ ≤ 1 that gives the volatility at the money, √level / V₁(0). It belongs to the rules that exclude arbitrage without a condition. If V₁ is free of butterfly arbitrage, so is λV₁ for λ ≤ 1, and the greater of two convex price functions is convex. Flat smiles stay flat. Where the two parts cross, the price has a kink. At the date of the first expiry the rule gives V₀ only where λV₁ is below it.
6. **One more design on single stocks, `monthly`.** The names of the fifth round have weekly expiries, but most underlyings have the standard monthly ones only: on 25 December 2026 the Cboe Options Exchange listed options on 5,384 underlyings, and 825 of them had weekly expiries. So of the expiries that a window uses after the announcement, we keep the standard monthly ones, those of the third Friday or of the business day before it if that is a holiday, and hide all others between two of them. A monthly expiry is kept if it has at least 12 quotes. A close with fewer than two of them is left out and counted. All rules are scored, with the three levels, before announcements and on ordinary days.

7. **One more design on SPX, NDX and RUT, `cycle`: the chain that most underlyings have.** [Cboe's standard cycle](https://www.cboe.com/us/options/trading/codes/) lists four monthly expiries at a time, those of the next two months and, after them, of the next two months of the underlying's quarterly cycle. There are three such cycles: January, April, July and October; February, May, August and November; March, June, September and December.
   - Each cycle is one design of a day, `cycle-1` to `cycle-3`. It keeps the four monthly expiries that a stock of this cycle would have. They come from the standard monthly expiries of the index, those that settle at the open, with at least 12 quotes, as in `monthlies`.
   - The first of the two next months is that of the nearest such expiry. If it is less than two days away, the count starts with the one after it.
   - Of the other expiries between the first and the last kept, every second one is hidden, from the first on, as in the sparse chains.
   - If one of the four expiries of a cycle is missing, the day has no design for it.
   - The error of a day is computed for each cycle as for any other design. The number that we report is the mean of the three, or of those that the day has.
   - Everything else is that of the other chains: all rules, the three levels, both fits and the smiles without a fit, in trading time, beyond and within two weeks.

   The quotes and the results of the other chains were known when this definition was written, and it has no pass mark. Before writing it we counted, without any error of a rule, for which days the four expiries exist. That is so on all days of SPX but one, 2 December 2024, for which the source has no expiry that settles at the open. On NDX at most 5 of 876 days lack one, for each cycle. RUT itself has the March cycle only: there `cycle-3` exists on 872 of 877 days, and the other two on none. So the number of RUT is that of one cycle.
8. **The local volatility on `cycle` and `monthly`.** The table of the fourth round compares the local volatility of the rules on a sparse chain with that of the full chain. The same comparison, with the same dates, strikes and error, is made for `cycle` and `monthlies` on the three indexes, and for `monthly` on the single stocks. There the full chain is all expiries that the window uses after the announcement, fitted by LSCW to the calls. The rules are the usual one, `rays`, `strike`, `shape`, `white` and `normal`, and `d2` as before.
9. **Intervals between the rules that exclude arbitrage.** `rays` is compared with `rays-variance`, `normal`, `quantiles` and `greater` on all chains, with the level a power of time and the same resampled weeks as in the other comparisons.
10. **The share of days with a violation.** A surface fails as a whole if one pair of neighboring expiries does. So for each rule, data set, clock, fit and chain we also give the share of the days on which at least one pair has a negative density, and on which the total variance falls in time for at least one pair. Both are counted everywhere and between the quoted strikes, for values below zero (−10⁻⁹) and below −0.001. The chain `all` hides nothing, so its share is that of the surface that one would use. On the single stocks a day is a close. For SPX in 2026, LSCW and `all`, somebody else had counted the days of `white` and `shape` before this was written.
11. **No `library` in the later tables.** The library averages along rays now, so its surface repeats `rays`, and the tables of later runs leave it out. Its old numbers stay in the runs of the tag.

Points 1 to 4 were pushed (7fcc9bc, 23:04) before their run. Points 5 and 6 were asked for during the run, when its numbers on the single stocks were already there, and only a small sample has been scored so far. Points 7 to 9 were asked for later in the same run. The definition of `cycle` was pushed before any error with it was computed, and before its code was written. Points 10 and 11 come from a check of the draft's claims against the results, after all of this.

**Three more additions, after a second reading.** Decided on 26 December 2026, after a second critical reading of the paper, while the full run of points 1 to 11 was under way. As before, nothing here is a claim, nothing has a pass rule, and nothing else changes. The reader had computed points 12 and 13 on SPX from July to December 2025 and on a part of the days of Bitcoin, so their direction there was known. This text was committed before the code of these points was written.

12. **White's rule with a test, `white-or-rays`.** One could use White's rule where it does no harm and average along rays elsewhere. For each pair of neighboring kept expiries we look at the values of point 1 over all weights and all strikes, quoted or not. If neither the least Durrleman g nor the least growth of the total variance in time of `white` is below −10⁻⁹, the pair passes, and `white` prices the hidden expiries between the two. Otherwise `rays` does. The variant `white-or-rays-log` takes `rays-log` instead. Both are computed from the errors and the checks that every run stores.
    - The level is the power of time, for which the test was made. On the single stocks the errors with the other two levels are given as well. There the test still chooses the rule, but it proves nothing, because the total variance at the money then follows another path in time.
    - The errors are those of the other rules, beyond two weeks and within them, on every data set, chain and fit. They are compared with `white` and with `rays`, with the usual intervals.
    - The share of the days with at least one pair that fails the test, by chain. `all` hides nothing.
    - The price of a test is that the rule of a pair may change overnight. So we follow each pair of expiries that are neighbors on two consecutive days of a data set, at most four calendar days apart, and give the share of these cases in which the rule changes, and the share of the days on which it changes for at least one pair. On the single stocks a day is a close, and both closes belong to one window of one announcement.
13. **Averages of log V along rays.** We test a condition for them that the reader proposed. Whether it is enough to exclude arbitrage is a question for a proof, not for this count. On a ray y = k/V let v(y) be the volatility of a smile, h = 1 − kV′/V and t = v′/v.
    - (C) V² ≤ 8h/(h² − 2h + 3) where h ≥ 1, and V² ≤ 4 exp(1 − 1/h) where h ≤ 1, for both smiles.
    - (W) On the ray both volatilities rise away from the money, both V² are convex in k (a second derivative of V²/2 above −10⁻⁶ counts, since the fit of CVI keeps the edge of its smiles straight only up to the accuracy of its solver), and for every weight (vt)²/4 + max(t₀², t₁²) ≤ 1. Here v and t are those of the average, v = v₀^(1−s) v₁^s and t = (1 − s)t₀ + s t₁.
    - A pair satisfies the condition if every ray has (C) or (W). Next to it we count the pairs that satisfy the condition for averages of V: V² − kVV′ ≤ 24 for both smiles, or both on straight wings, on every ray.
    - No run stores what this needs, so the smiles are fitted again, exactly as in the runs. We take every snapshot of every data set, every chain, LSCW and CVI, in the main clock of the data set, and the single stocks with LSCW. The rays are a grid on the knots of both smiles, between them, and up to 60 times as far as the last knot. We timed two snapshots before writing this, and looked at no share.
14. **Why White's rule fails on single stocks.** In the run of 25 December the total variance of `white` falls in time for 388 of the 8,617 distinct pairs of LSCW, and between quoted strikes for 267 of them. Of these 267, 265 lie before an announcement. This was known before this text was written, and so were their counts by design and name.
    - We count the pairs that fail between quoted strikes by window, design, and classes of T₀ and T₁: T₀ up to 3, 7, 14 and more days, and T₁ up to 14, 30 and more days.
    - At a fixed strike, with x = k/√t, the growth d log V²/d log t of `white` is the sum of two parts. The first, log(V₁(x√T₁)²/V₀(x√T₀)²)/log(T₁/T₀), is how much the total variance grows from one expiry to the other at equal x. The second, −½ x d log V²/dx, is negative on both sides of a smile, since x moves toward the money as time passes. We give both parts at the strike where the growth is least, and the first one at the money, θ = log(V₁(0)²/V₀(0)²)/log(T₁/T₀).
    - Our guess, written before we looked at any of these pairs: the first expiry already contains the announcement, so θ is near 0, and then the second part wins close to the money. To test it, we give the share of the pairs that fail by classes of θ (below 0.1, 0.25, 0.5, 1, and above), before announcements and on ordinary days.
    - We look at twelve of the pairs from the quotes on: the four with the least growth, the four nearest to the median, and the four with the greatest growth, at most one for each announcement. If the quotes or the fit are at fault, we say so.

**One more, after point 14.** Decided on 26 December 2026, when the numbers of points 12 to 14 were known on most data, and with them the share of the days on which `white` fails between quoted strikes, up to 19% on SPX. For the single stocks we also knew that no failure is forced by the quotes. For the indexes nobody had looked at this or at the size of the failures. Nothing here is a claim, and this text was committed before its code was written.

15. **How large the failures of White's rule are, and whether the quotes force them.** The question is whether a total variance that falls in time comes from the rule or from our fit. It is asked for each pair of neighbors, with the smiles of LSCW, on every data set in its main clock. The table shows SPX, NDX and RUT with the chains `all`, `cycle` and `thin-0.4`, and the single stocks.
    - **Size.** Let w(t, K) be the total variance of `white` at the date t and a fixed strike K. For t < t′ in the gap, ends included, the fall is √(w(t, K)/t′) − √(w(t′, K)/t′), in points of volatility: what the implied volatility at the later date lacks for the total variance not to fall. We do not take the difference of the two implied volatilities, because an implied volatility may fall in time without arbitrage. For each pair on which `white` fails we take the largest fall, (a) over all strikes of the search of point 1 and (b) over those for which both averaged strikes lie between the quotes of their smiles, at both dates. The dates are 65, equally spaced in log t.
    - **Half the spread there.** For (b) we give next to it half the distance between two values of the same rule at t′ and K: with both smiles at the ask, and with both at the bid, joined by straight lines between the quotes. Beyond the quotes there is no spread, so (a) has none. A quote whose bid has no implied volatility is left out.
    - **Do the quotes force it?** We look for a fall that remains with the side of the spread that favors the rule: the smiles at the bid at the earlier date and at the ask at the later one. One of the two dates is that of an expiry, and K is one of its quoted strikes. The date in the gap is one at which the rule reads the same expiry at another of its quoted strikes. Only the other expiry is read between its quotes, by straight lines. If such a fall exists, every pair of smiles inside the spreads has one, up to these lines. If none exists, the failure belongs to the rule together with the smiles that were fitted, and other smiles inside the spreads may not have it.
    - For each data set and chain: the pairs, those that fail in (a) and in (b), the median and the largest fall of each, the median half-spread, the share of the falls in (b) that are larger than their half-spread, and the number of pairs on which the quotes force a fall.

**And one more, after the final run.** Decided on 26 December 2026. Point 15 measures the falls with the smiles of LSCW only, but `white` fails on many more pairs with CVI, on nearly every day of the indexes between all expiries. A reader measured the falls with CVI on 36 surfaces of the indexes, chosen where a bound on the fall is largest, and found falls of up to 0.42 points between quoted strikes, at most 17% of half the spread there. Nobody has looked at the other surfaces. Nothing here is a claim, and this text was committed before the run.

16. **The size of the failures with CVI.** The same numbers as in point 15, with the smiles of CVI, on the data sets of the indexes and coins. The single stocks have the first fit only, as before.

**And paired tests between the rules, last of all.** Decided on 27 December 2026, when every result above was known and the paper was written. The question was how sure one can be that `rays` is farther from the quotes than the closest rules without a guarantee. The answer was known in outline from the intervals above. Nothing here is a claim, and nothing has a pass rule.

17. **Blocks of four weeks, paired tests, and all chains together.** Errors are those of the tables of the paper: the mean over the hidden quotes of a day, beyond two weeks, with the level a power of time (the usual rule has the linear one), in the main clock of the data set. A row is a data set and one of the chains `cycle`, `monthlies`, `thin-0.4` and `thin-0.8`, 20 in all.
    - **All rows together.** The mean over the 20 rows of the log of the ratio of the two errors, as a change in percent. The blocks of the calendar are drawn for all rows at once, because the rows share days and markets.
    - **Blocks of four weeks.** All intervals above resample whole ISO weeks. But the differences between two rules in neighboring weeks are correlated, by about 0.5, and single weeks give standard errors that are about 30% too small. So the intervals and standard errors of the paper now resample blocks of four weeks, counted from the first week of the comparison. No mean moves. The claims keep single weeks, as fixed before their data were read, and so do the tables of this file above point 17.
    - **Standard errors.** The tables of errors in the article give the standard error of each mean, from the same blocks. The errors of the rules move together, so two standard errors in a row cannot be used to compare two rules.
    - **Paired tests.** For that we added the test of Diebold and Mariano (1995), after the results were known. In each row it compares each rule of the article's tables with `rays`. The statistic is the mean of the daily differences of the two errors over its standard error, from the same blocks of four weeks. It is compared with Student's t with one degree of freedom less than there are blocks, two-sided and at 5%. We fixed this form of the test before we computed it, and did not change it. Each test is for one comparison by itself, without a correction for their number.
    - **What we computed and do not use.** Before this we had computed model confidence sets at 95%, with single weeks, for each row: `rays` was outside the set of all rules without a guarantee in 11 of the 20 rows with LSCW and in 15 with CVI, and the paper does not use them.
    - The programs are `standard_error`, `diebold_mariano` and `pooled` in `src/experiments/benchmark/rules_report.py`.

**The numbers of this section.** They come from the final run (see "The final run"): all rules, data sets and designs, with the corrected forwards. They replace those of a run of 25 December 2026, which had wrong forwards at some expiries and neither `greater` nor the designs `cycle` and `monthly`. Changes are from the other rule to `rays`, with 95% intervals. A positive one means that `rays` has the larger error. In the tables of the test of point 12 they go from the rule named to `white-or-rays`. If a table does not say otherwise, it shows LSCW and the main clock of the data set.

`python -m experiments.benchmark.additions` prints every table of this section from the reports of a run, and more of them than are shown here.

**Rays against White's rule, with the level a power of time beyond two weeks and within them, and beyond them with the linear level and the hidden expiry's own**

| Data | Chain | `white` | `rays` | change | `white` | `rays` | change | linear | own |
|---|---|---|---|---|---|---|---|---|---|
| `spx-2026` | one-out | 0.013 | 0.013 | 0% [−1%, +1%] | 0.352 | 0.350 | 0% [−1%, 0%] | −3% [−4%, −1%] | −38% [−43%, −35%] |
| `spx-2026` | monthlies | 0.164 | 0.175 | +7% [−3%, +17%] | 0.790 | 0.903 | +14% [+2%, +28%] | −10% [−13%, −5%] | −6% [−22%, +15%] |
| `spx-2026` | cycle | 0.229 | 0.238 | +4% [−4%, +12%] | 0.790 | 0.902 | +14% [+2%, +28%] | −12% [−14%, −9%] | −34% [−44%, −24%] |
| `spx-2026` | thin-0.4 | 0.261 | 0.300 | +15% [+13%, +18%] | 0.975 | 1.079 | +11% [+9%, +12%] | −19% [−21%, −16%] | −41% [−46%, −35%] |
| `spx-2026` | thin-0.8 | 0.986 | 1.080 | +9% [+5%, +14%] | 1.642 | 1.886 | +15% [+12%, +18%] | −18% [−20%, −15%] | −21% [−27%, −14%] |
| `spx-2023-24` | one-out | 0.047 | 0.048 | +1% [−1%, +2%] | 0.238 | 0.242 | +1% [+1%, +2%] | −3% [−8%, +1%] | −66% [−74%, −58%] |
| `spx-2023-24` | monthlies | 0.256 | 0.288 | +12% [+8%, +17%] | 0.489 | 0.626 | +28% [+21%, +38%] | −1% [−5%, +4%] | −51% [−59%, −41%] |
| `spx-2023-24` | cycle | 0.348 | 0.386 | +11% [+7%, +15%] | 0.489 | 0.626 | +28% [+21%, +37%] | −9% [−12%, −6%] | −60% [−64%, −56%] |
| `spx-2023-24` | thin-0.4 | 0.358 | 0.384 | +7% [+5%, +10%] | 0.515 | 0.547 | +6% [+4%, +9%] | −17% [−19%, −15%] | −58% [−60%, −54%] |
| `spx-2023-24` | thin-0.8 | 0.964 | 1.131 | +17% [+13%, +22%] | 0.854 | 1.037 | +21% [+17%, +26%] | −18% [−19%, −16%] | −40% [−44%, −36%] |
| `ndx` | one-out | 0.058 | 0.059 | +1% [0%, +1%] | 0.343 | 0.343 | 0% [−1%, +1%] | −3% [−4%, −2%] | −41% [−46%, −37%] |
| `ndx` | monthlies | 0.251 | 0.241 | −4% [−7%, −2%] | 0.615 | 0.633 | +3% [−2%, +8%] | −10% [−14%, −7%] | −52% [−57%, −47%] |
| `ndx` | cycle | 0.281 | 0.271 | −4% [−6%, −1%] | 0.615 | 0.633 | +3% [−2%, +8%] | −11% [−13%, −8%] | −52% [−57%, −48%] |
| `ndx` | thin-0.4 | 0.328 | 0.328 | 0% [−1%, +1%] | 0.624 | 0.642 | +3% [+2%, +4%] | −6% [−7%, −5%] | −41% [−43%, −38%] |
| `ndx` | thin-0.8 | 0.801 | 0.842 | +5% [+3%, +7%] | 0.970 | 1.051 | +8% [+7%, +10%] | −9% [−11%, −7%] | −36% [−41%, −32%] |
| `rut` | one-out | 0.060 | 0.061 | +1% [0%, +1%] | 0.171 | 0.172 | +1% [0%, +1%] | +1% [0%, +2%] | −27% [−42%, −19%] |
| `rut` | monthlies | 0.122 | 0.126 | +3% [+1%, +5%] | 0.340 | 0.357 | +5% [+1%, +9%] | −3% [−6%, −1%] | −44% [−57%, −34%] |
| `rut` | cycle | 0.153 | 0.158 | +3% [+2%, +5%] | 0.346 | 0.362 | +5% [+1%, +9%] | −3% [−5%, 0%] | −44% [−57%, −34%] |
| `rut` | thin-0.4 | 0.170 | 0.172 | +2% [+1%, +3%] | 0.367 | 0.370 | +1% [0%, +1%] | −2% [−3%, −1%] | −47% [−55%, −38%] |
| `rut` | thin-0.8 | 0.402 | 0.433 | +8% [+5%, +11%] | 0.553 | 0.572 | +3% [+2%, +5%] | −3% [−5%, 0%] | −37% [−44%, −29%] |
| `btc-2022-24` | one-out | 0.502 | 0.503 | 0% [−1%, +1%] | 0.589 | 0.588 | 0% [−1%, +1%] | −11% [−13%, −9%] | −7% [−10%, −3%] |
| `btc-2022-24` | thin-0.4 | 0.557 | 0.560 | +1% [0%, +2%] | 0.522 | 0.521 | 0% [−1%, +1%] | −11% [−13%, −9%] | −13% [−17%, −8%] |
| `btc-2022-24` | thin-0.8 | 1.057 | 1.060 | 0% [−1%, +1%] | 0.754 | 0.758 | 0% [−1%, +1%] | −16% [−18%, −14%] | −9% [−13%, −4%] |
| `eth-2022-24` | one-out | 0.536 | 0.539 | +1% [0%, +2%] | 0.587 | 0.588 | 0% [−1%, +1%] | −11% [−13%, −8%] | −6% [−9%, −2%] |
| `eth-2022-24` | thin-0.4 | 0.591 | 0.593 | 0% [−1%, +1%] | 0.570 | 0.567 | 0% [−1%, 0%] | −11% [−13%, −8%] | −10% [−13%, −7%] |
| `eth-2022-24` | thin-0.8 | 1.228 | 1.231 | 0% [−1%, +2%] | 0.801 | 0.804 | 0% [0%, +1%] | −15% [−18%, −13%] | −1% [−5%, +3%] |
| `spx-dev` | one-out | 0.007 | 0.007 | 0% [−1%, +1%] | 0.321 | 0.325 | +1% [0%, +3%] | −3% [−5%, −1%] | −72% [−85%, −58%] |
| `spx-dev` | monthlies | 0.099 | 0.109 | +10% [−1%, +26%] | 0.624 | 0.745 | +19% [+2%, +47%] | −7% [−16%, +4%] | −50% [−66%, −30%] |
| `spx-dev` | cycle | 0.156 | 0.170 | +9% [+1%, +18%] | 0.624 | 0.745 | +19% [+2%, +47%] | −10% [−16%, −3%] | −60% [−68%, −51%] |
| `spx-dev` | thin-0.4 | 0.154 | 0.163 | +6% [−1%, +12%] | 0.771 | 0.846 | +10% [+6%, +13%] | −13% [−18%, −8%] | −49% [−55%, −43%] |
| `spx-dev` | thin-0.8 | 0.793 | 0.826 | +4% [−5%, +14%] | 1.271 | 1.602 | +26% [+20%, +32%] | −12% [−18%, −6%] | −36% [−43%, −29%] |
| `spx-test` | one-out | 0.015 | 0.015 | +1% [−2%, +3%] | 0.333 | 0.334 | 0% [−1%, +1%] | 0% [−2%, +2%] | −70% [−79%, −54%] |
| `spx-test` | monthlies | 0.189 | 0.204 | +8% [−1%, +16%] | 0.601 | 0.772 | +28% [+17%, +39%] | −7% [−16%, +1%] | −55% [−70%, −36%] |
| `spx-test` | cycle | 0.243 | 0.229 | −6% [−15%, +3%] | 0.601 | 0.772 | +28% [+17%, +39%] | −13% [−18%, −8%] | −57% [−66%, −47%] |
| `spx-test` | thin-0.4 | 0.266 | 0.296 | +11% [+7%, +16%] | 0.870 | 0.918 | +5% [+2%, +8%] | −13% [−17%, −9%] | −33% [−39%, −26%] |
| `spx-test` | thin-0.8 | 1.132 | 1.205 | +6% [+1%, +13%] | 1.509 | 1.659 | +10% [+5%, +15%] | −16% [−19%, −12%] | −16% [−26%, −6%] |
| `btc-test` | one-out | 0.560 | 0.566 | +1% [−1%, +5%] | 0.349 | 0.351 | 0% [−1%, +2%] | −11% [−15%, −9%] | +4% [−3%, +12%] |
| `btc-test` | thin-0.4 | 0.619 | 0.627 | +1% [−1%, +4%] | 0.245 | 0.249 | +2% [0%, +3%] | −11% [−14%, −8%] | +3% [−7%, +12%] |
| `btc-test` | thin-0.8 | 1.184 | 1.153 | −3% [−6%, +1%] | 0.469 | 0.477 | +2% [0%, +4%] | −13% [−16%, −11%] | −5% [−12%, +1%] |
| `eth-test` | one-out | 0.123 | 0.125 | +2% [−2%, +5%] | 0.377 | 0.378 | 0% [−2%, +4%] | −2% [−6%, +2%] | −4% [−9%, +1%] |
| `eth-test` | thin-0.4 | 0.140 | 0.142 | +2% [−3%, +7%] | 0.230 | 0.230 | 0% [−3%, +2%] | −2% [−7%, +3%] | −1% [−8%, +6%] |
| `eth-test` | thin-0.8 | 0.359 | 0.370 | +3% [−1%, +8%] | 0.428 | 0.434 | +1% [0%, +4%] | −5% [−10%, +2%] | +3% [−5%, +12%] |

Not shown: the errors with the linear level and the hidden expiry's own, and the same table for `greater`. The command prints both.

**Distance to the mid beyond two weeks, in half-spreads, and the change to `rays` by it and by the distance outside the spread**

| Data | Chain | usual | `strike` | `shape` | `white` | `rays` | from usual | outside the spread | from `strike` | outside the spread |
|---|---|---|---|---|---|---|---|---|---|---|
| `spx-2026` | one-out | 0.296 | 0.299 | 0.288 | 0.287 | 0.289 | −2% [−3%, −2%] | −10% | −3% [−4%, −3%] | −6% |
| `spx-2026` | monthlies | 0.688 | 0.710 | 0.547 | 0.553 | 0.565 | −18% [−25%, −10%] | −37% | −20% [−26%, −14%] | −36% |
| `spx-2026` | cycle | 1.196 | 1.194 | 0.731 | 0.737 | 0.743 | −38% [−42%, −34%] | −59% | −38% [−41%, −34%] | −57% |
| `spx-2026` | thin-0.4 | 1.285 | 1.393 | 0.861 | 0.844 | 0.901 | −30% [−32%, −28%] | −50% | −35% [−37%, −34%] | −56% |
| `spx-2026` | thin-0.8 | 3.858 | 3.896 | 1.775 | 1.737 | 1.848 | −52% [−54%, −50%] | −64% | −53% [−54%, −51%] | −64% |
| `spx-2023-24` | one-out | 0.316 | 0.316 | 0.309 | 0.309 | 0.310 | −2% [−3%, −1%] | −3% | −2% [−3%, −1%] | −4% |
| `spx-2023-24` | monthlies | 0.724 | 0.684 | 0.658 | 0.655 | 0.696 | −4% [−8%, +1%] | −8% | +2% [−1%, +5%] | +4% |
| `spx-2023-24` | cycle | 1.121 | 1.040 | 0.848 | 0.848 | 0.896 | −20% [−23%, −17%] | −30% | −14% [−17%, −11%] | −18% |
| `spx-2023-24` | thin-0.4 | 1.251 | 1.230 | 0.932 | 0.922 | 0.962 | −23% [−25%, −21%] | −36% | −22% [−24%, −20%] | −33% |
| `spx-2023-24` | thin-0.8 | 3.335 | 2.907 | 1.745 | 1.696 | 1.881 | −44% [−46%, −41%] | −55% | −35% [−38%, −33%] | −46% |
| `ndx` | one-out | 0.372 | 0.365 | 0.356 | 0.355 | 0.357 | −4% [−5%, −3%] | −10% | −2% [−3%, −1%] | −4% |
| `ndx` | monthlies | 0.735 | 0.762 | 0.665 | 0.669 | 0.654 | −11% [−15%, −7%] | −16% | −14% [−17%, −12%] | −22% |
| `ndx` | cycle | 0.892 | 0.909 | 0.740 | 0.744 | 0.731 | −18% [−21%, −15%] | −26% | −20% [−22%, −17%] | −30% |
| `ndx` | thin-0.4 | 1.034 | 1.024 | 0.836 | 0.836 | 0.836 | −19% [−21%, −17%] | −29% | −18% [−20%, −17%] | −28% |
| `ndx` | thin-0.8 | 2.333 | 2.259 | 1.456 | 1.451 | 1.493 | −36% [−38%, −33%] | −47% | −34% [−36%, −32%] | −44% |
| `rut` | one-out | 0.344 | 0.345 | 0.339 | 0.339 | 0.340 | −1% [−2%, 0%] | +4% | −1% [−2%, −1%] | −1% |
| `rut` | monthlies | 0.495 | 0.476 | 0.435 | 0.437 | 0.446 | −10% [−14%, −6%] | −18% | −6% [−8%, −4%] | −7% |
| `rut` | cycle | 0.623 | 0.595 | 0.527 | 0.529 | 0.543 | −13% [−17%, −8%] | −23% | −9% [−11%, −6%] | −10% |
| `rut` | thin-0.4 | 0.659 | 0.647 | 0.563 | 0.564 | 0.569 | −14% [−16%, −11%] | −16% | −12% [−14%, −10%] | −11% |
| `rut` | thin-0.8 | 1.306 | 1.283 | 0.950 | 0.954 | 0.995 | −24% [−28%, −20%] | −33% | −22% [−25%, −20%] | −29% |
| `btc-2022-24` | one-out | 1.561 | 1.201 | 1.149 | 1.149 | 1.152 | −26% [−31%, −21%] | −41% | −4% [−5%, −3%] | −7% |
| `btc-2022-24` | thin-0.4 | 1.550 | 1.260 | 1.209 | 1.209 | 1.215 | −22% [−27%, −17%] | −33% | −4% [−5%, −2%] | −5% |
| `btc-2022-24` | thin-0.8 | 2.992 | 2.096 | 1.811 | 1.816 | 1.819 | −39% [−44%, −33%] | −51% | −13% [−16%, −11%] | −18% |
| `eth-2022-24` | one-out | 1.525 | 1.265 | 1.199 | 1.200 | 1.204 | −21% [−25%, −17%] | −33% | −5% [−6%, −4%] | −8% |
| `eth-2022-24` | thin-0.4 | 1.529 | 1.302 | 1.258 | 1.259 | 1.264 | −17% [−21%, −13%] | −27% | −3% [−4%, −2%] | −4% |
| `eth-2022-24` | thin-0.8 | 3.082 | 2.263 | 2.001 | 2.019 | 2.021 | −34% [−39%, −29%] | −45% | −11% [−12%, −9%] | −14% |

Not shown: `spx-dev`, `spx-test` and the coins of 2025. The command prints all data sets.

**Single stocks, fits to calls by LSCW: `strike`, `rays` and the change, by level, and the change from the usual rule to `rays` with the power of time**

| Closes | linear | change | power | change | hidden expiry's | change | from usual |
|---|---|---|---|---|---|---|---|
| before results, next | 0.153 / 0.146 | −5% [−11%, 0%] | 0.181 / 0.185 | +2% [−2%, +6%] | 0.073 / 0.064 | −12% [−18%, −6%] | +20% [−16%, +63%] |
| before results, ends | 0.182 / 0.161 | −12% [−20%, −4%] | 0.744 / 0.753 | +1% [−2%, +4%] | 0.119 / 0.092 | −23% [−31%, −11%] | +313% [+211%, +456%] |
| before results, monthly | 0.043 / 0.041 | −5% [−11%, +4%] | 0.067 / 0.066 | −3% [−8%, +3%] | 0.042 / 0.039 | −7% [−14%, −2%] | +52% [−4%, +153%] |
| ordinary days, next | 0.157 / 0.144 | −8% [−12%, −5%] | 0.164 / 0.151 | −8% [−12%, −5%] | 0.056 / 0.043 | −23% [−32%, −14%] | −4% [−17%, +11%] |
| ordinary days, ends | 0.292 / 0.243 | −17% [−25%, −7%] | 0.244 / 0.198 | −19% [−26%, −13%] | 0.141 / 0.087 | −39% [−47%, −29%] | −32% [−43%, −20%] |
| ordinary days, monthly | 0.081 / 0.069 | −15% [−25%, −6%] | 0.075 / 0.062 | −17% [−27%, −9%] | 0.048 / 0.036 | −26% [−35%, −15%] | −24% [−40%, −5%] |
| before results, across | 3.064 / 3.156 | +3% [+2%, +4%] | 3.601 / 3.690 | +2% [+2%, +3%] | 0.162 / 0.130 | −20% [−31%, −7%] | +20% [+18%, +23%] |

**The same by the distance to the mid**

| Closes | linear | change | power | change | hidden expiry's | change | from usual |
|---|---|---|---|---|---|---|---|
| before results, next | 0.537 / 0.528 | −2% [−3%, 0%] | 0.598 / 0.601 | +1% [−1%, +2%] | 0.407 / 0.396 | −3% [−5%, −1%] | +12% [−1%, +25%] |
| before results, ends | 0.584 / 0.559 | −4% [−7%, −2%] | 1.300 / 1.308 | +1% [−1%, +2%] | 0.470 / 0.437 | −7% [−11%, −3%] | +124% [+96%, +153%] |
| before results, monthly | 0.349 / 0.346 | −1% [−2%, 0%] | 0.427 / 0.424 | −1% [−2%, 0%] | 0.332 / 0.327 | −1% [−3%, −1%] | +21% [+11%, +31%] |
| ordinary days, next | 0.530 / 0.508 | −4% [−5%, −3%] | 0.538 / 0.518 | −4% [−5%, −2%] | 0.370 / 0.346 | −6% [−9%, −4%] | −2% [−7%, +2%] |
| ordinary days, ends | 0.721 / 0.654 | −9% [−13%, −5%] | 0.655 / 0.595 | −9% [−12%, −6%] | 0.494 / 0.418 | −15% [−19%, −11%] | −18% [−23%, −11%] |
| ordinary days, monthly | 0.415 / 0.396 | −5% [−7%, −2%] | 0.405 / 0.387 | −4% [−7%, −2%] | 0.348 / 0.328 | −6% [−8%, −3%] | −7% [−11%, −1%] |
| before results, across | 3.752 / 3.838 | +2% [+1%, +3%] | 4.309 / 4.392 | +2% [+1%, +3%] | 0.544 / 0.503 | −8% [−12%, −3%] | +17% [+15%, +19%] |

**Single stocks with the monthly expiries kept (`monthly`), fits to calls by LSCW: the error of every rule, before results and on ordinary days, by level**

| Rule | linear | power | hidden expiry's | linear | power | hidden expiry's |
|---|---|---|---|---|---|---|
| `rays` | 0.041 | 0.066 | 0.039 | 0.069 | 0.062 | 0.036 |
| `bass` | 0.045 | 0.077 | 0.045 | 0.105 | 0.116 | 0.099 |
| `blend` | 0.083 | 0.155 | 0.085 | 0.568 | 0.527 | 0.502 |
| `d1` | 0.041 | 0.067 | 0.039 | 0.071 | 0.063 | 0.036 |
| `d2` | 0.041 | 0.065 | 0.039 | 0.067 | 0.061 | 0.036 |
| `diffusion` | 0.045 | 0.061 | 0.047 | 0.111 | 0.124 | 0.114 |
| `greater` | 0.110 | 0.111 | 0.115 | 0.204 | 0.223 | 0.219 |
| `implicit` | 0.065 | 0.065 | 0.068 | 0.119 | 0.132 | 0.124 |
| `normal` | 0.042 | 0.074 | 0.039 | 0.092 | 0.077 | 0.046 |
| `quantiles` | 0.042 | 0.073 | 0.039 | 0.092 | 0.077 | 0.046 |
| `rays-log` | 0.041 | 0.066 | 0.039 | 0.071 | 0.063 | 0.036 |
| `rays-variance` | 0.041 | 0.066 | 0.039 | 0.068 | 0.062 | 0.037 |
| `shape` | 0.041 | 0.066 | 0.039 | 0.070 | 0.063 | 0.036 |
| `strike` | 0.043 | 0.067 | 0.042 | 0.081 | 0.075 | 0.048 |
| `white` | 0.044 | 0.073 | 0.043 | 0.074 | 0.062 | 0.043 |

Of the 718 closes before results 41 have too few monthly expiries and 677 are scored. Of the 540 on ordinary days it is 26 and 514. The command prints the same counts for the options out of the money.

**Violations over all chains, clocks and data sets (11 of 11)**

| Data | Fit | Rule |  | pairs of smiles | distinct | below −0.001 | below −0.01 | of | least |
|---|---|---|---|---|---|---|---|---|---|
| indexes and coins | lscw | `strike` | density | 8 | 7 | 0 | 0 | 228,167 | −0.0003 |
| indexes and coins | lscw | `strike` | density, inside the quotes | 5 | 4 | 0 | 0 | 228,167 | −0.0003 |
| indexes and coins | lscw | `shape` | density | 1,005 | 680 | 1 | 0 | 228,167 | −0.0016 |
| indexes and coins | lscw | `shape` | density, inside the quotes | 511 | 325 | 1 | 0 | 228,167 | −0.0016 |
| indexes and coins | lscw | `shape` | calendar | 15,801 | 9,974 | 9,429 | 5,808 | 228,167 | −0.7 |
| indexes and coins | lscw | `shape` | calendar, inside the quotes | 479 | 300 | 251 | 122 | 228,167 | −0.21 |
| indexes and coins | lscw | `white` | density | 69 | 58 | 0 | 0 | 228,167 | −0.00097 |
| indexes and coins | lscw | `white` | density, inside the quotes | 42 | 33 | 0 | 0 | 228,167 | −0.00097 |
| indexes and coins | lscw | `white` | calendar | 4,723 | 3,290 | 2,834 | 1,188 | 228,167 | −0.36 |
| indexes and coins | lscw | `white` | calendar, inside the quotes | 526 | 387 | 323 | 186 | 228,167 | −0.18 |
| indexes and coins | cvi | `strike` | density | 99 | 83 | 8 | 0 | 227,705 | −0.0025 |
| indexes and coins | cvi | `strike` | density, inside the quotes | 27 | 20 | 0 | 0 | 227,705 | −0.00079 |
| indexes and coins | cvi | `shape` | density | 2,575 | 2,147 | 79 | 0 | 227,705 | −0.0034 |
| indexes and coins | cvi | `shape` | density, inside the quotes | 1,340 | 1,065 | 29 | 0 | 227,705 | −0.0031 |
| indexes and coins | cvi | `shape` | calendar | 190,719 | 130,379 | 127,302 | 91,901 | 227,705 | −13 |
| indexes and coins | cvi | `shape` | calendar, inside the quotes | 3,881 | 3,077 | 2,641 | 934 | 227,705 | −3.4 |
| indexes and coins | cvi | `white` | density | 1,182 | 993 | 57 | 0 | 227,705 | −0.0025 |
| indexes and coins | cvi | `white` | density, inside the quotes | 573 | 460 | 22 | 0 | 227,705 | −0.0025 |
| indexes and coins | cvi | `white` | calendar | 66,071 | 49,260 | 42,859 | 15,859 | 227,705 | −1.1 |
| indexes and coins | cvi | `white` | calendar, inside the quotes | 2,812 | 2,280 | 1,808 | 510 | 227,705 | −0.22 |
| stocks | lscw | `strike` | density | 17 | 17 | 10 | 0 | 9,991 | −0.002 |
| stocks | lscw | `strike` | density, inside the quotes | 11 | 11 | 6 | 0 | 9,991 | −0.0019 |
| stocks | lscw | `shape` | density | 1 | 1 | 0 | 0 | 9,991 | −5.3e−08 |
| stocks | lscw | `shape` | calendar | 144 | 144 | 142 | 100 | 9,991 | −0.2 |
| stocks | lscw | `shape` | calendar, inside the quotes | 7 | 7 | 7 | 3 | 9,991 | −0.14 |
| stocks | lscw | `white` | density | 16 | 16 | 4 | 0 | 9,991 | −0.0039 |
| stocks | lscw | `white` | density, inside the quotes | 7 | 7 | 2 | 0 | 9,991 | −0.0014 |
| stocks | lscw | `white` | calendar | 441 | 441 | 438 | 388 | 9,991 | −0.28 |
| stocks | lscw | `white` | calendar, inside the quotes | 304 | 304 | 301 | 274 | 9,991 | −0.26 |
| stocks | cvi | `strike` | density | 1 | 1 | 0 | 0 | 9,960 | −0.00089 |
| stocks | cvi | `strike` | density, inside the quotes | 1 | 1 | 0 | 0 | 9,960 | −8e−05 |
| stocks | cvi | `shape` | density | 1 | 1 | 0 | 0 | 9,960 | −3.3e−06 |
| stocks | cvi | `shape` | calendar | 4,914 | 4,913 | 4,871 | 4,331 | 9,960 | −1.7 |
| stocks | cvi | `shape` | calendar, inside the quotes | 843 | 843 | 833 | 780 | 9,960 | −0.71 |
| stocks | cvi | `white` | density | 1 | 1 | 0 | 0 | 9,960 | −0.00014 |
| stocks | cvi | `white` | calendar | 2,201 | 2,201 | 2,165 | 1,312 | 9,960 | −0.54 |
| stocks | cvi | `white` | calendar, inside the quotes | 799 | 799 | 788 | 481 | 9,960 | −0.21 |

Not shown: `d1`, `d2`, `rays-log`, the options out of the money, and the counts by data set. The command prints them. `rays` and `rays-variance` have no violation.

**Share of the days, in percent, on which some pair of neighbors has a violation: LSCW on all expiries, the main clock**

| Data | Rule | Days | density, below 0 | density, below −0.001 | density inside the quotes, below 0 | density inside the quotes, below −0.001 | calendar, below 0 | calendar, below −0.001 | calendar inside the quotes, below 0 | calendar inside the quotes, below −0.001 |
|---|---|---|---|---|---|---|---|---|---|---|
| `spx-2026` | `shape` | 242 | 31.4 | 0.0 | 16.9 | 0.0 | 88.0 | 85.5 | 19.4 | 15.3 |
| `spx-2026` | `white` | 242 | 4.5 | 0.0 | 3.3 | 0.0 | 69.8 | 64.5 | 16.1 | 12.8 |
| `spx-2023-24` | `shape` | 393 | 10.4 | 0.0 | 7.6 | 0.0 | 62.6 | 60.6 | 8.4 | 6.1 |
| `spx-2023-24` | `white` | 393 | 1.0 | 0.0 | 0.5 | 0.0 | 26.0 | 18.1 | 7.1 | 2.8 |
| `ndx` | `shape` | 876 | 4.2 | 0.0 | 2.4 | 0.0 | 28.1 | 25.7 | 3.7 | 3.2 |
| `ndx` | `white` | 876 | 0.2 | 0.0 | 0.0 | 0.0 | 22.3 | 18.0 | 3.4 | 2.7 |
| `rut` | `shape` | 877 | 0.1 | 0.0 | 0.0 | 0.0 | 12.3 | 11.2 | 1.5 | 1.3 |
| `rut` | `white` | 877 | 0.0 | 0.0 | 0.0 | 0.0 | 6.3 | 5.4 | 2.5 | 1.7 |
| `btc-2022-24` | `shape` | 1096 | 0.0 | 0.0 | 0.0 | 0.0 | 8.1 | 8.0 | 0.0 | 0.0 |
| `btc-2022-24` | `white` | 1096 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.4 | 0.0 | 0.0 |
| `eth-2022-24` | `shape` | 1096 | 0.0 | 0.0 | 0.0 | 0.0 | 9.4 | 9.3 | 0.2 | 0.2 |
| `eth-2022-24` | `white` | 1096 | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 1.2 | 0.0 | 0.0 |
| `spx-dev` | `shape` | 117 | 15.4 | 0.0 | 8.5 | 0.0 | 74.4 | 70.9 | 8.5 | 7.7 |
| `spx-dev` | `white` | 117 | 0.9 | 0.0 | 0.9 | 0.0 | 53.0 | 52.1 | 8.5 | 8.5 |
| `spx-test` | `shape` | 126 | 10.3 | 0.0 | 4.0 | 0.0 | 80.2 | 73.8 | 10.3 | 7.1 |
| `spx-test` | `white` | 126 | 0.8 | 0.0 | 0.0 | 0.0 | 59.5 | 54.0 | 7.9 | 7.1 |
| `btc-test` | `shape` | 184 | 0.0 | 0.0 | 0.0 | 0.0 | 8.2 | 8.2 | 0.0 | 0.0 |
| `btc-test` | `white` | 184 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 | 1.6 | 0.0 | 0.0 |
| `eth-test` | `shape` | 184 | 0.0 | 0.0 | 0.0 | 0.0 | 7.6 | 7.6 | 0.0 | 0.0 |
| `eth-test` | `white` | 184 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.5 | 0.0 | 0.0 |

Not shown: the other chains, CVI, the calendar clock of the coins, the other rules and the single stocks. The command prints them.

**`rays` against the other rules that exclude arbitrage, beyond two weeks, the level a power of time**

| Data | Chain | `rays` | `rays-variance` | change | `normal` | change | `quantiles` | change | `greater` | change |
|---|---|---|---|---|---|---|---|---|---|---|
| `spx-2026` | one-out | 0.013 | 0.013 | −1% [−2%, 0%] | 0.013 | −3% [−5%, −1%] | 0.013 | −5% [−9%, −2%] | 1.125 | −99% [−99%, −99%] |
| `spx-2026` | monthlies | 0.175 | 0.218 | −20% [−24%, −15%] | 0.161 | +9% [+4%, +14%] | 0.161 | +9% [+3%, +14%] | 2.711 | −94% [−95%, −92%] |
| `spx-2026` | cycle | 0.238 | 0.298 | −20% [−24%, −16%] | 0.270 | −12% [−17%, −6%] | 0.277 | −14% [−20%, −9%] | 5.149 | −95% [−96%, −95%] |
| `spx-2026` | thin-0.4 | 0.300 | 0.360 | −17% [−18%, −15%] | 0.504 | −40% [−42%, −39%] | 0.552 | −46% [−47%, −44%] | 6.560 | −95% [−96%, −95%] |
| `spx-2026` | thin-0.8 | 1.080 | 1.324 | −18% [−21%, −16%] | 1.923 | −44% [−45%, −42%] | 2.044 | −47% [−49%, −45%] | 10.976 | −90% [−91%, −90%] |
| `spx-2023-24` | one-out | 0.048 | 0.048 | −1% [−2%, 0%] | 0.049 | −4% [−6%, −2%] | 0.050 | −5% [−8%, −3%] | 0.792 | −94% [−95%, −93%] |
| `spx-2023-24` | monthlies | 0.288 | 0.336 | −14% [−17%, −12%] | 0.270 | +7% [+5%, +8%] | 0.269 | +7% [+5%, +9%] | 1.833 | −84% [−87%, −81%] |
| `spx-2023-24` | cycle | 0.386 | 0.467 | −17% [−20%, −15%] | 0.375 | +3% [+1%, +5%] | 0.378 | +2% [0%, +4%] | 3.823 | −90% [−92%, −88%] |
| `spx-2023-24` | thin-0.4 | 0.384 | 0.441 | −13% [−15%, −11%] | 0.483 | −20% [−23%, −18%] | 0.510 | −25% [−28%, −22%] | 4.925 | −92% [−93%, −91%] |
| `spx-2023-24` | thin-0.8 | 1.131 | 1.459 | −22% [−25%, −20%] | 1.602 | −29% [−32%, −27%] | 1.696 | −33% [−36%, −31%] | 8.323 | −86% [−87%, −85%] |
| `ndx` | one-out | 0.059 | 0.060 | −1% [−2%, −1%] | 0.060 | −1% [−3%, 0%] | 0.060 | −2% [−4%, 0%] | 0.725 | −92% [−93%, −90%] |
| `ndx` | monthlies | 0.241 | 0.251 | −4% [−6%, −2%] | 0.247 | −3% [−5%, −1%] | 0.248 | −3% [−5%, −1%] | 1.705 | −86% [−88%, −84%] |
| `ndx` | cycle | 0.271 | 0.283 | −4% [−6%, −3%] | 0.298 | −9% [−12%, −7%] | 0.300 | −10% [−12%, −7%] | 2.611 | −90% [−91%, −88%] |
| `ndx` | thin-0.4 | 0.328 | 0.339 | −3% [−4%, −2%] | 0.401 | −18% [−20%, −16%] | 0.410 | −20% [−22%, −18%] | 2.980 | −89% [−90%, −88%] |
| `ndx` | thin-0.8 | 0.842 | 0.956 | −12% [−14%, −10%] | 1.223 | −31% [−33%, −29%] | 1.261 | −33% [−36%, −31%] | 5.282 | −84% [−85%, −83%] |
| `rut` | one-out | 0.061 | 0.061 | −1% [−1%, 0%] | 0.061 | −1% [−1%, 0%] | 0.061 | −1% [−1%, 0%] | 0.384 | −84% [−88%, −80%] |
| `rut` | monthlies | 0.126 | 0.136 | −7% [−10%, −6%] | 0.124 | +1% [0%, +2%] | 0.124 | +2% [0%, +3%] | 0.752 | −83% [−87%, −79%] |
| `rut` | cycle | 0.158 | 0.172 | −8% [−11%, −6%] | 0.157 | +1% [−1%, +2%] | 0.156 | +1% [0%, +3%] | 1.050 | −85% [−89%, −81%] |
| `rut` | thin-0.4 | 0.172 | 0.181 | −5% [−7%, −4%] | 0.178 | −3% [−5%, −2%] | 0.179 | −4% [−5%, −3%] | 1.367 | −87% [−90%, −84%] |
| `rut` | thin-0.8 | 0.433 | 0.520 | −17% [−19%, −14%] | 0.510 | −15% [−18%, −12%] | 0.521 | −17% [−20%, −14%] | 2.575 | −83% [−85%, −81%] |
| `btc-2022-24` | one-out | 0.503 | 0.513 | −2% [−3%, −1%] | 0.793 | −37% [−42%, −32%] | 0.819 | −39% [−44%, −34%] | 2.254 | −78% [−81%, −74%] |
| `btc-2022-24` | thin-0.4 | 0.560 | 0.572 | −2% [−3%, −1%] | 0.829 | −32% [−38%, −27%] | 0.854 | −34% [−40%, −29%] | 2.340 | −76% [−79%, −73%] |
| `btc-2022-24` | thin-0.8 | 1.060 | 1.094 | −3% [−4%, −2%] | 2.187 | −52% [−56%, −47%] | 2.270 | −53% [−58%, −49%] | 3.677 | −71% [−75%, −68%] |
| `eth-2022-24` | one-out | 0.539 | 0.554 | −3% [−3%, −2%] | 0.866 | −38% [−42%, −34%] | 0.907 | −41% [−45%, −37%] | 2.542 | −79% [−81%, −76%] |
| `eth-2022-24` | thin-0.4 | 0.593 | 0.608 | −2% [−3%, −2%] | 0.877 | −32% [−37%, −28%] | 0.914 | −35% [−40%, −30%] | 2.544 | −77% [−80%, −73%] |
| `eth-2022-24` | thin-0.8 | 1.231 | 1.284 | −4% [−5%, −3%] | 2.634 | −53% [−57%, −50%] | 2.765 | −55% [−59%, −52%] | 4.038 | −70% [−72%, −67%] |

Not shown: `spx-dev`, `spx-test` and the coins of 2025. The command prints them. The days are those of the table of the distance to the mid.

**Error of the local volatility beyond two weeks, in points of volatility, the level a power of time**

| Data | Chain | usual | `strike` | `shape` | `white` | `normal` | `d2` | `rays` | from usual |
|---|---|---|---|---|---|---|---|---|---|
| `spx-2026` | monthlies | 0.78 | 0.78 | 0.52 | 0.54 | 0.54 | 0.54 | 0.54 | −30% [−35%, −25%] |
| `spx-2026` | cycle | 0.74 | 0.73 | 0.45 | 0.46 | 0.48 | 0.47 | 0.47 | −37% [−40%, −33%] |
| `spx-2026` | thin-0.4 | 0.69 | 0.70 | 0.47 | 0.47 | 0.55 | 0.49 | 0.49 | −29% [−32%, −26%] |
| `spx-2026` | thin-0.8 | 1.25 | 1.26 | 0.72 | 0.72 | 0.87 | 0.77 | 0.77 | −38% [−41%, −36%] |
| `spx-2023-24` | monthlies | 0.68 | 0.66 | 0.57 | 0.57 | 0.58 | 0.59 | 0.58 | −14% [−17%, −11%] |
| `spx-2023-24` | cycle | 0.63 | 0.60 | 0.50 | 0.51 | 0.51 | 0.52 | 0.52 | −18% [−21%, −15%] |
| `spx-2023-24` | thin-0.4 | 0.63 | 0.61 | 0.51 | 0.50 | 0.55 | 0.52 | 0.52 | −18% [−20%, −16%] |
| `spx-2023-24` | thin-0.8 | 1.05 | 1.00 | 0.70 | 0.68 | 0.79 | 0.73 | 0.73 | −30% [−33%, −27%] |
| `ndx` | monthlies | 0.82 | 0.82 | 0.69 | 0.69 | 0.69 | 0.68 | 0.68 | −17% [−19%, −14%] |
| `ndx` | cycle | 0.77 | 0.76 | 0.62 | 0.62 | 0.63 | 0.62 | 0.61 | −20% [−22%, −18%] |
| `ndx` | thin-0.4 | 0.85 | 0.84 | 0.72 | 0.72 | 0.79 | 0.73 | 0.73 | −14% [−15%, −12%] |
| `ndx` | thin-0.8 | 1.39 | 1.36 | 0.92 | 0.91 | 1.09 | 0.94 | 0.94 | −32% [−34%, −30%] |
| `rut` | monthlies | 0.67 | 0.66 | 0.56 | 0.57 | 0.56 | 0.57 | 0.57 | −15% [−18%, −12%] |
| `rut` | cycle | 0.74 | 0.73 | 0.61 | 0.61 | 0.61 | 0.62 | 0.61 | −17% [−20%, −14%] |
| `rut` | thin-0.4 | 0.75 | 0.75 | 0.65 | 0.65 | 0.69 | 0.66 | 0.66 | −12% [−15%, −9%] |
| `rut` | thin-0.8 | 1.17 | 1.17 | 0.91 | 0.91 | 1.05 | 0.95 | 0.94 | −20% [−23%, −16%] |
| `btc-2022-24` | thin-0.4 | 2.21 | 2.15 | 1.90 | 1.88 | 2.09 | 1.88 | 1.92 | −13% [−16%, −10%] |
| `btc-2022-24` | thin-0.8 | 3.59 | 3.31 | 2.83 | 2.78 | 4.08 | 2.79 | 2.86 | −21% [−24%, −17%] |
| `eth-2022-24` | thin-0.4 | 2.80 | 2.76 | 2.34 | 2.32 | 2.57 | 2.33 | 2.36 | −16% [−18%, −13%] |
| `eth-2022-24` | thin-0.8 | 4.43 | 4.14 | 3.40 | 3.36 | 5.14 | 3.45 | 3.47 | −22% [−25%, −18%] |
| stocks | monthly, before results | 2.60 | 3.05 | 3.23 | 3.34 | 3.23 | 3.20 | 3.23 | +24% [+20%, +29%] |
| stocks | monthly, ordinary days | 2.29 | 2.28 | 2.65 | 2.53 | 2.68 | 2.42 | 2.63 | +15% [−4%, +40%] |

Not shown: `spx-dev`, `spx-test` and the coins of 2025. The command prints them, without the column `d2`.

**White's rule with a test, beyond two weeks, the level a power of time**

| Data | Chain | `white` | `rays` | `white-or-rays` | `white-or-rays-log` | from `rays` | from `white` | days that fail | pairs that fail | pairs that change | nights with a change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `spx-2026` | all | – | – | – | – | – | – | 70.7% | 3.3% | 4.6% | 73.8% |
| `spx-2026` | one-out | 0.013 | 0.013 | 0.013 | 0.013 | 0% [−1%, +1%] | 0% [0%, 0%] | 47.5% | 3.0% | 5.4% | 32.1% |
| `spx-2026` | monthlies | 0.164 | 0.175 | 0.166 | 0.164 | −5% [−14%, +4%] | +1% [0%, +3%] | 36.0% | 3.8% | 4.1% | 39.2% |
| `spx-2026` | cycle | 0.229 | 0.238 | 0.231 | 0.229 | −3% [−10%, +5%] | +1% [0%, +2%] | 3.6% | 1.3% | 1.7% | 4.3% |
| `spx-2026` | thin-0.4 | 0.261 | 0.300 | 0.260 | 0.261 | −13% [−15%, −12%] | 0% [0%, 0%] | 14.0% | 2.6% | 3.3% | 6.5% |
| `spx-2026` | thin-0.8 | 0.986 | 1.080 | 0.986 | 0.987 | −9% [−12%, −5%] | 0% [0%, 0%] | 2.5% | 0.8% | 0.0% | 0.0% |
| `spx-2023-24` | all | – | – | – | – | – | – | 26.7% | 0.9% | 1.4% | 38.6% |
| `spx-2023-24` | one-out | 0.047 | 0.048 | 0.047 | 0.047 | −1% [−2%, +1%] | 0% [0%, 0%] | 18.1% | 0.7% | 1.3% | 11.9% |
| `spx-2023-24` | monthlies | 0.256 | 0.288 | 0.256 | 0.256 | −11% [−15%, −7%] | 0% [0%, 0%] | 5.1% | 0.6% | 1.0% | 8.8% |
| `spx-2023-24` | cycle | 0.348 | 0.386 | 0.348 | 0.348 | −10% [−13%, −7%] | 0% [0%, 0%] | 1.6% | 0.6% | 0.9% | 2.7% |
| `spx-2023-24` | thin-0.4 | 0.358 | 0.384 | 0.358 | 0.358 | −7% [−9%, −5%] | 0% [0%, 0%] | 5.1% | 0.9% | 1.7% | 3.4% |
| `spx-2023-24` | thin-0.8 | 0.964 | 1.131 | 0.964 | 0.965 | −15% [−18%, −12%] | 0% [0%, 0%] | 1.8% | 0.6% | 3.0% | 3.1% |
| `ndx` | all | – | – | – | – | – | – | 22.4% | 1.0% | 1.6% | 30.5% |
| `ndx` | one-out | 0.058 | 0.059 | 0.058 | 0.058 | −1% [−1%, 0%] | 0% [0%, 0%] | 14.3% | 0.8% | 1.6% | 11.8% |
| `ndx` | monthlies | 0.251 | 0.241 | 0.251 | 0.251 | +4% [+2%, +7%] | 0% [0%, 0%] | 8.4% | 1.0% | 1.2% | 10.7% |
| `ndx` | cycle | 0.281 | 0.271 | 0.281 | 0.281 | +4% [+1%, +6%] | 0% [0%, 0%] | 4.3% | 1.6% | 1.9% | 5.0% |
| `ndx` | thin-0.4 | 0.328 | 0.328 | 0.328 | 0.328 | 0% [−1%, +1%] | 0% [0%, 0%] | 4.6% | 0.8% | 0.4% | 0.9% |
| `ndx` | thin-0.8 | 0.801 | 0.842 | 0.802 | 0.801 | −5% [−7%, −3%] | 0% [0%, 0%] | 1.5% | 0.5% | 0.4% | 0.5% |
| `rut` | all | – | – | – | – | – | – | 6.3% | 0.2% | 0.4% | 9.8% |
| `rut` | one-out | 0.060 | 0.061 | 0.060 | 0.060 | −1% [−1%, 0%] | 0% [0%, 0%] | 4.0% | 0.2% | 0.5% | 3.7% |
| `rut` | monthlies | 0.122 | 0.126 | 0.122 | 0.122 | −3% [−5%, −1%] | 0% [0%, 0%] | 0.7% | 0.1% | 0.1% | 1.2% |
| `rut` | cycle | 0.153 | 0.158 | 0.153 | 0.153 | −3% [−5%, −2%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| `rut` | thin-0.4 | 0.170 | 0.172 | 0.170 | 0.170 | −2% [−3%, −1%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| `rut` | thin-0.8 | 0.402 | 0.433 | 0.402 | 0.402 | −7% [−10%, −5%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| `btc-2022-24` | all | – | – | – | – | – | – | 0.4% | 0.0% | 0.1% | 0.5% |
| `btc-2022-24` | one-out | 0.502 | 0.503 | 0.502 | 0.502 | 0% [−1%, +1%] | 0% [0%, 0%] | 0.4% | 0.1% | 0.1% | 0.5% |
| `btc-2022-24` | thin-0.4 | 0.557 | 0.560 | 0.557 | 0.557 | −1% [−2%, 0%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| `btc-2022-24` | thin-0.8 | 1.057 | 1.060 | 1.057 | 1.057 | 0% [−1%, +1%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| `eth-2022-24` | all | – | – | – | – | – | – | 1.2% | 0.2% | 0.2% | 1.6% |
| `eth-2022-24` | one-out | 0.536 | 0.539 | 0.536 | 0.536 | −1% [−2%, 0%] | 0% [0%, 0%] | 1.1% | 0.2% | 0.4% | 1.8% |
| `eth-2022-24` | thin-0.4 | 0.591 | 0.593 | 0.591 | 0.591 | 0% [−1%, +1%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| `eth-2022-24` | thin-0.8 | 1.228 | 1.231 | 1.228 | 1.228 | 0% [−2%, +1%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |

**The same within two weeks**

| Data | Chain | `white` | `rays` | `white-or-rays` | `white-or-rays-log` | from `rays` | from `white` |
|---|---|---|---|---|---|---|---|
| `spx-2026` | one-out | 0.352 | 0.350 | 0.351 | 0.352 | 0% [0%, +1%] | 0% [0%, 0%] |
| `spx-2026` | monthlies | 0.790 | 0.903 | 0.792 | 0.790 | −12% [−21%, −1%] | 0% [0%, +1%] |
| `spx-2026` | cycle | 0.790 | 0.902 | 0.791 | 0.790 | −12% [−21%, −1%] | 0% [0%, 0%] |
| `spx-2026` | thin-0.4 | 0.975 | 1.079 | 0.981 | 0.976 | −9% [−10%, −8%] | +1% [0%, +1%] |
| `spx-2026` | thin-0.8 | 1.642 | 1.886 | 1.644 | 1.642 | −13% [−15%, −11%] | 0% [0%, 0%] |
| `spx-2023-24` | one-out | 0.238 | 0.242 | 0.238 | 0.238 | −1% [−2%, −1%] | 0% [0%, 0%] |
| `spx-2023-24` | monthlies | 0.489 | 0.626 | 0.489 | 0.489 | −22% [−27%, −17%] | 0% [0%, 0%] |
| `spx-2023-24` | cycle | 0.489 | 0.626 | 0.489 | 0.489 | −22% [−27%, −17%] | 0% [0%, 0%] |
| `spx-2023-24` | thin-0.4 | 0.515 | 0.547 | 0.516 | 0.515 | −6% [−8%, −3%] | 0% [0%, 0%] |
| `spx-2023-24` | thin-0.8 | 0.854 | 1.037 | 0.854 | 0.854 | −18% [−21%, −15%] | 0% [0%, 0%] |
| `ndx` | one-out | 0.343 | 0.343 | 0.343 | 0.343 | 0% [−1%, +1%] | 0% [0%, 0%] |
| `ndx` | monthlies | 0.615 | 0.633 | 0.615 | 0.615 | −3% [−7%, +2%] | 0% [0%, 0%] |
| `ndx` | cycle | 0.615 | 0.633 | 0.615 | 0.615 | −3% [−8%, +2%] | 0% [0%, 0%] |
| `ndx` | thin-0.4 | 0.624 | 0.642 | 0.624 | 0.624 | −3% [−4%, −2%] | 0% [0%, 0%] |
| `ndx` | thin-0.8 | 0.970 | 1.051 | 0.970 | 0.970 | −8% [−9%, −6%] | 0% [0%, 0%] |
| `rut` | one-out | 0.171 | 0.172 | 0.171 | 0.171 | −1% [−1%, 0%] | 0% [0%, 0%] |
| `rut` | monthlies | 0.340 | 0.357 | 0.340 | 0.340 | −5% [−8%, −1%] | 0% [0%, 0%] |
| `rut` | cycle | 0.346 | 0.362 | 0.346 | 0.346 | −5% [−8%, −1%] | 0% [0%, 0%] |
| `rut` | thin-0.4 | 0.367 | 0.370 | 0.367 | 0.367 | −1% [−1%, 0%] | 0% [0%, 0%] |
| `rut` | thin-0.8 | 0.553 | 0.572 | 0.553 | 0.553 | −3% [−4%, −2%] | 0% [0%, 0%] |
| `btc-2022-24` | one-out | 0.589 | 0.588 | 0.589 | 0.589 | 0% [−1%, +1%] | 0% [0%, 0%] |
| `btc-2022-24` | thin-0.4 | 0.522 | 0.521 | 0.522 | 0.522 | 0% [−1%, +1%] | 0% [0%, 0%] |
| `btc-2022-24` | thin-0.8 | 0.754 | 0.758 | 0.754 | 0.754 | 0% [−1%, +1%] | 0% [0%, 0%] |
| `eth-2022-24` | one-out | 0.587 | 0.588 | 0.587 | 0.587 | 0% [−1%, +1%] | 0% [0%, 0%] |
| `eth-2022-24` | thin-0.4 | 0.570 | 0.567 | 0.570 | 0.570 | 0% [0%, +1%] | 0% [0%, 0%] |
| `eth-2022-24` | thin-0.8 | 0.801 | 0.804 | 0.801 | 0.801 | 0% [−1%, 0%] | 0% [0%, 0%] |

**The same on the single stocks, fits to calls by LSCW, by level**

| Level | Closes | `white` | `rays` | `white-or-rays` | `white-or-rays-log` | from `rays` | from `white` | closes that fail | pairs that fail | pairs that change | nights with a change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| linear | before results, next | 0.145 | 0.146 | 0.152 | 0.153 | +4% [−3%, +12%] | +5% [+3%, +9%] | 26.5% | 6.0% | 5.6% | 24.3% |
| linear | before results, ends | 0.190 | 0.161 | 0.194 | 0.194 | +21% [+7%, +35%] | +2% [0%, +4%] | 23.7% | 23.7% | 22.6% | 22.6% |
| linear | before results, monthly | 0.044 | 0.041 | 0.045 | 0.045 | +10% [−3%, +23%] | +3% [0%, +10%] | 7.7% | 6.9% | 5.1% | 5.6% |
| linear | ordinary days, next | 0.147 | 0.144 | 0.147 | 0.147 | +2% [−1%, +5%] | 0% [0%, 0%] | 2.2% | 0.5% | 1.0% | 3.4% |
| linear | ordinary days, ends | 0.275 | 0.243 | 0.275 | 0.275 | +13% [+9%, +18%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| linear | ordinary days, monthly | 0.074 | 0.069 | 0.074 | 0.074 | +8% [+1%, +14%] | 0% [0%, 0%] | 0.4% | 0.3% | 0.5% | 0.6% |
| linear | before results, across | 3.065 | 3.156 | 3.065 | 3.065 | −3% [−3%, −2%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| power | before results, next | 0.212 | 0.185 | 0.204 | 0.204 | +11% [+5%, +19%] | −4% [−7%, −2%] | 26.5% | 6.0% | 5.6% | 24.3% |
| power | before results, ends | 0.850 | 0.753 | 0.819 | 0.820 | +9% [+7%, +11%] | −4% [−5%, −3%] | 23.7% | 23.7% | 22.6% | 22.6% |
| power | before results, monthly | 0.073 | 0.066 | 0.070 | 0.069 | +6% [+3%, +9%] | −5% [−11%, −1%] | 7.7% | 6.9% | 5.1% | 5.6% |
| power | ordinary days, next | 0.153 | 0.151 | 0.153 | 0.153 | +1% [−1%, +3%] | 0% [−1%, 0%] | 2.2% | 0.5% | 1.0% | 3.4% |
| power | ordinary days, ends | 0.200 | 0.198 | 0.200 | 0.200 | +1% [−2%, +5%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| power | ordinary days, monthly | 0.062 | 0.062 | 0.062 | 0.062 | +1% [−3%, +5%] | 0% [0%, 0%] | 0.4% | 0.3% | 0.5% | 0.6% |
| power | before results, across | 3.648 | 3.690 | 3.648 | 3.648 | −1% [−1%, −1%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| hidden expiry's | before results, next | 0.076 | 0.064 | 0.076 | 0.076 | +19% [+7%, +33%] | −1% [−5%, +3%] | 26.5% | 6.0% | 5.6% | 24.3% |
| hidden expiry's | before results, ends | 0.130 | 0.092 | 0.131 | 0.131 | +42% [+21%, +60%] | 0% [−1%, +2%] | 23.7% | 23.7% | 22.6% | 22.6% |
| hidden expiry's | before results, monthly | 0.043 | 0.039 | 0.044 | 0.044 | +13% [+5%, +23%] | +1% [−1%, +5%] | 7.7% | 6.9% | 5.1% | 5.6% |
| hidden expiry's | ordinary days, next | 0.059 | 0.043 | 0.059 | 0.060 | +37% [+18%, +61%] | 0% [0%, 0%] | 2.2% | 0.5% | 1.0% | 3.4% |
| hidden expiry's | ordinary days, ends | 0.103 | 0.087 | 0.103 | 0.103 | +19% [+10%, +30%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |
| hidden expiry's | ordinary days, monthly | 0.043 | 0.036 | 0.043 | 0.043 | +19% [+8%, +33%] | 0% [0%, 0%] | 0.4% | 0.3% | 0.5% | 0.6% |
| hidden expiry's | before results, across | 0.670 | 0.130 | 0.670 | 0.670 | +414% [+360%, +483%] | 0% [0%, 0%] | 0.0% | 0.0% | 0.0% | 0.0% |

With `all` nothing is hidden, so it has shares but no errors. A night is a step from one day to the next one with the same pair. Not shown: CVI, `spx-dev`, `spx-test`, the coins of 2025, and the options out of the money of single stocks. The command prints them.

**What point 12 shows.** Beyond two weeks the errors of `white-or-rays` are those of `white` to within 1.3%, and between 15% smaller and 4% larger than those of `rays`. On the full chains the test fails for at least one pair on 71% of the days of `spx-2026`, 27% of `spx-2023-24`, 22% of `ndx` and 6% of `rut`, and from one day to the next the rule of at least one pair changes in 74%, 39%, 31% and 10% of the cases. On the coins both shares are below 2%. On single stocks before results, with the power of time, `white-or-rays` is 4% better than `white` on *next* and 4% on *ends*, and 11% and 9% worse than `rays`.

**Share of the pairs of neighbors that satisfy the condition for averages of log V along rays**

| Data | Fit | all | one-out | monthlies | cycle | thin-0.4 | thin-0.8 |
|---|---|---|---|---|---|---|---|
| `spx-2026` | lscw | 91.3% of 13,103 | 90.9% of 8,820 | 71.3% of 3,749 | 75.7% of 2,178 | 81.2% of 1,487 | 74.7% of 724 |
| `spx-2026` | cvi | 97.5% of 13,103 | 97.0% of 8,820 | 92.4% of 3,749 | 99.1% of 2,178 | 97.2% of 1,487 | 98.5% of 724 |
| `spx-2023-24` | lscw | 95.4% of 20,841 | 94.3% of 14,028 | 90.7% of 5,947 | 77.7% of 3,528 | 81.8% of 2,351 | 75.2% of 1,162 |
| `spx-2023-24` | cvi | 94.1% of 20,841 | 94.3% of 14,028 | 85.0% of 5,947 | 99.4% of 3,528 | 95.4% of 2,351 | 96.8% of 1,162 |
| `ndx` | lscw | 88.4% of 38,264 | 85.6% of 25,796 | 77.0% of 11,998 | 69.6% of 7,845 | 76.4% of 5,242 | 72.5% of 2,620 |
| `ndx` | cvi | 93.7% of 38,214 | 94.0% of 25,796 | 88.8% of 11,998 | 95.9% of 7,845 | 94.3% of 5,242 | 95.6% of 2,620 |
| `rut` | lscw | 99.1% of 25,199 | 98.6% of 17,051 | 96.7% of 7,051 | 98.1% of 2,616 | 98.3% of 5,089 | 98.7% of 2,622 |
| `rut` | cvi | 98.2% of 25,199 | 98.4% of 17,051 | 94.9% of 7,051 | 99.9% of 2,616 | 99.3% of 5,089 | 99.3% of 2,622 |
| `btc-2022-24` | lscw | 80.2% of 8,369 | 78.1% of 5,987 | – | – | 82.5% of 3,922 | 83.1% of 2,034 |
| `btc-2022-24` | cvi | 90.4% of 8,369 | 90.8% of 5,987 | – | – | 92.1% of 3,922 | 96.0% of 2,034 |
| `eth-2022-24` | lscw | 80.7% of 8,165 | 78.0% of 5,839 | – | – | 81.4% of 3,811 | 81.4% of 1,916 |
| `eth-2022-24` | cvi | 92.5% of 8,165 | 92.7% of 5,839 | – | – | 94.5% of 3,811 | 96.7% of 1,916 |
| `spx-dev` | lscw | 87.9% of 6,248 | 88.5% of 4,213 | 79.0% of 1,756 | 73.8% of 1,053 | 85.7% of 708 | 79.7% of 350 |
| `spx-dev` | cvi | 95.0% of 6,248 | 96.0% of 4,213 | 90.8% of 1,756 | 99.3% of 1,053 | 98.2% of 708 | 98.6% of 350 |
| `spx-test` | lscw | 85.8% of 6,826 | 84.8% of 4,593 | 69.0% of 1,963 | 79.8% of 1,134 | 77.1% of 767 | 70.3% of 377 |
| `spx-test` | cvi | 98.6% of 6,826 | 98.8% of 4,593 | 97.1% of 1,963 | 98.9% of 1,134 | 98.3% of 767 | 99.2% of 377 |
| `btc-test` | lscw | 90.3% of 1,563 | 88.3% of 1,110 | – | – | 88.7% of 692 | 93.5% of 368 |
| `btc-test` | cvi | 95.3% of 1,563 | 95.1% of 1,110 | – | – | 98.3% of 692 | 99.5% of 368 |
| `eth-test` | lscw | 96.2% of 1,591 | 95.8% of 1,119 | – | – | 94.1% of 694 | 95.7% of 368 |
| `eth-test` | cvi | 98.7% of 1,591 | 98.7% of 1,119 | – | – | 99.6% of 694 | 100.0% of 368 |

**What point 13 shows.** The condition for averages of V holds on every pair of every data set and chain, with both fits. That for averages of log V holds on 69.0% to 99.1% of the pairs with LSCW and on 85.0% to 100.0% with CVI, by data set and chain. On the single stocks, with LSCW, it holds on 98.3% of 6,346 pairs of *next*, 94.8% of 1,258 pairs of *ends*, 94.5% of 1,380 pairs of *monthly* and 84.7% of 1,013 of *across*, and that for V on all. A pair without the condition need not have an arbitrage: over all chains and clocks, averages of log V have a negative density on 2 distinct pairs only, all with LSCW.

- **The control.** One program scored every rule at one commit, so `rays`, `strike` and `shape` need no separate control. "The final run" says how far their errors moved from the published ones. LSCW accepts every chain. CVI refuses one, that of NDX with all expiries on 16 March 2026, and 17 fits of stocks on 13 closes, 3 of them with the design `monthly`.
- **The largest violations of `white`.** For 22 pairs, the one with the least growth of each data set and of the single stocks, with LSCW and with CVI, the smiles were fitted again and the values computed with 40 digits. They agree with those of the run. With LSCW, V falls in time at a fixed strike by up to 5.3% on NDX (11 August 2025, a chain of `cycle`, between 39 and 130 days, at 4.6 standard deviations from the money, beyond the quotes), and by 6.7% on ULTA (29 May 2024, between 2 and 51 days, at 2.3 standard deviations, between the quotes).

**What the pairs of point 14 show.** These counts and those of points 13 and 15 come from smiles that were fitted again on 26 December, with the corrected forwards. They are the smiles of the final run: on every data set they give the same pairs with the same largest V² − kVV′, to within 10⁻⁶ with LSCW. With the design `monthly` these are 9,991 distinct pairs. The total variance of `white` falls between quoted strikes for 304 pairs, 300 of them before an announcement.

| θ | Before: pairs | that fail | Ordinary: pairs | that fail |
|---|---|---|---|---|
| below 0.1 | 26 | 26 | 4 | 2 |
| 0.1 to 0.25 | 313 | 122 | 1 | 0 |
| 0.25 to 0.5 | 2,072 | 149 | 14 | 0 |
| 0.5 to 1 | 2,604 | 3 | 1,391 | 0 |
| above 1 | 1,030 | 0 | 2,536 | 2 |

- **The rule and the event.** Both expiries contain the announcement, so the total variance at the money grows much more slowly than time: θ is below 0.5 for 40% of the pairs before an announcement and for 0.5% on ordinary days. The rule moves a fixed strike in units of √t, so the strike that is 1.35 standard deviations of the first expiry away from the money (the median over the pairs that fail) corresponds to one at 2.6 standard deviations of the second. There the smile of the second expiry is steep: its second part, kV′/V, is 0.57 in the median, and at most 0.74. The first part, 0.51 in the median, does not make up for it. In 95% of the cases the growth is least at the date of the second expiry.
- **Our guess was half right.** θ is small, but not near 0: its median over the pairs that fail is 0.25. And the fall is not close to the money.
- **The quotes have a share in it.** For 28 of the pairs θ is below 0.1. Most of these are neighboring weekly expiries two to seven weeks away, whose spreads at the money overlap, so the quotes do not tell how much the variance grows. Of the 304 pairs, 184 fail below the money, where the calls are in the money and have wide spreads. The run has 183 of these also with the options out of the money, and only 36 of them fail there. Above the money, 114 of 120 do, but there the two fits get the same calls.
- **No pair fails on the quotes alone.** For 296 of the 304 pairs there are quotes at strikes that allow the question whether the total variance of `white` would still fall between two dates at a quoted strike if both smiles were at the bid at the earlier date and the second one at the ask at its own. It does for none of them. So these are violations of the fitted surface, not of every surface inside the spreads.
- **Along rays.** For the twelve pairs the total variance at the same strike always grows, by at least 0.05 in the same unit.

**What point 15 shows.** The falls are in points of volatility, at any strike (the first *fail*, *median* and *largest*) and between quoted strikes (the second). *asked* counts the pairs that fail at any strike and have quotes at strikes that allow the question whether the quotes force a fall. This column was added when the results were known. The other pairs are mostly expiries of the same day or of neighboring days.

| Data | Chain | pairs | fail | median | largest | fail | median | largest | half the spread | falls above it | asked | forced by the quotes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `spx-dev` | `all` | 6,248 | 207 | 0.001 | 0.108 | 12 | 0.005 | 0.049 | 1.204 | 0.0% | 201 | 0 |
| `spx-dev` | `cycle` | 1,053 | 24 | 0.043 | 0.180 | 3 | 0.009 | 0.009 | 3.019 | 0.0% | 24 | 0 |
| `spx-dev` | `thin-0.4` | 708 | 28 | 0.074 | 0.351 | 1 | 0.039 | 0.039 | 1.752 | 0.0% | 28 | 0 |
| `spx-test` | `all` | 6,826 | 221 | 0.001 | 0.061 | 12 | 0.002 | 0.018 | 0.894 | 0.0% | 219 | 0 |
| `spx-test` | `cycle` | 1,134 | 19 | 0.040 | 0.076 | 0 | – | – | – | – | 19 | 0 |
| `spx-test` | `thin-0.4` | 767 | 26 | 0.099 | 0.364 | 1 | 0.018 | 0.018 | 0.845 | 0.0% | 26 | 0 |
| `spx-2026` | `all` | 13,103 | 421 | 0.001 | 0.090 | 57 | 0.002 | 0.042 | 1.069 | 0.0% | 406 | 0 |
| `spx-2026` | `cycle` | 2,178 | 26 | 0.044 | 0.277 | 7 | 0.028 | 0.059 | 0.917 | 0.0% | 26 | 0 |
| `spx-2026` | `thin-0.4` | 1,487 | 37 | 0.025 | 0.557 | 11 | 0.018 | 0.101 | 1.086 | 0.0% | 37 | 0 |
| `spx-2023-24` | `all` | 20,841 | 176 | 0.000 | 0.043 | 36 | 0.000 | 0.043 | 0.707 | 0.0% | 143 | 0 |
| `spx-2023-24` | `cycle` | 3,528 | 19 | 0.033 | 0.083 | 0 | – | – | – | – | 19 | 0 |
| `spx-2023-24` | `thin-0.4` | 2,351 | 19 | 0.040 | 0.186 | 0 | – | – | – | – | 19 | 0 |
| `ndx` | `all` | 38,264 | 376 | 0.001 | 0.229 | 34 | 0.000 | 0.052 | 1.346 | 0.0% | 330 | 0 |
| `ndx` | `cycle` | 7,845 | 124 | 0.059 | 0.824 | 6 | 0.145 | 0.255 | 3.550 | 0.0% | 124 | 0 |
| `ndx` | `thin-0.4` | 5,242 | 40 | 0.078 | 0.419 | 2 | 0.160 | 0.248 | 3.346 | 0.0% | 40 | 0 |
| `rut` | `all` | 25,199 | 60 | 0.001 | 0.059 | 22 | 0.000 | 0.034 | 1.041 | 0.0% | 50 | 1 |
| `rut` | `cycle` | 2,616 | 0 | – | – | 0 | – | – | – | – | 0 | 0 |
| `rut` | `thin-0.4` | 5,089 | 0 | – | – | 0 | – | – | – | – | 0 | 0 |
| `stocks` | `each pair` | 9,991 | 441 | 0.151 | 21.723 | 304 | 0.077 | 9.670 | 8.567 | 0.0% | 430 | 0 |

- **Between quoted strikes the falls on the indexes are very small.** On the full chains 173 pairs fail there. Their median fall is at most 0.005 points in every sample, 22 of the falls are above 0.01, and the largest is 0.052, next to half-spreads of about one point. No fall is above 5.2% of its half-spread. On the chains `cycle` and `thin-0.4` fewer pairs fail but the falls are larger, up to 0.26 points and 14% of the half-spread.
- **The quotes do not force them.** Of the 204 index pairs of the table that fail between quoted strikes, 170 allow the question, and the quotes force a fall on none of them. So the failures come from the rule together with our fitted smiles, and other smiles inside the spreads may not have them. The one forced fall in the table is on a pair of RUT whose smiles fail only beyond the quotes. It comes from a single quote: on 4 November 2024 the call of 15 November at 2500 has a higher bid, 1.75, than the one at 2450, 1.70.
- **How to read the share of the days.** On the full chains the total variance falls between quoted strikes on 16.1% of the days of `spx-2026`, 8.5% of `spx-dev`, 7.9% of `spx-test`, 7.1% of `spx-2023-24`, 3.4% of `ndx` and 2.5% of `rut`. These shares say how often a surface of this rule has an arbitrage, not that somebody could trade on it. With the failures of the density they are 18.6%, 9.4%, 7.9% and 7.6% on the four samples of SPX, and there the least g is −5·10⁻⁵.
- **On the single stocks the falls are larger.** Between quoted strikes the median is 0.077 points and the largest 9.7. Only 124 of the 304 pairs have a bid and an ask there. For these the median is 0.049, the largest fall 2.2, and the largest share of the half-spread 72%. The largest falls of all are at calls deep in the money whose bid has no implied volatility.

**What point 16 shows.** The same table with the smiles of CVI. The single stocks are not in it, because the program measures them with the first fit only.

| Data | Chain | pairs | fail | median | largest | fail | median | largest | half the spread | falls above it | asked | forced by the quotes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `spx-dev` | `all` | 6,248 | 1,534 | 0.001 | 0.417 | 138 | 0.000 | 0.130 | 1.217 | 0.0% | 1,411 | 0 |
| `spx-dev` | `cycle` | 1,053 | 18 | 0.040 | 0.128 | 0 | – | – | – | – | 18 | 0 |
| `spx-dev` | `thin-0.4` | 708 | 52 | 0.079 | 0.630 | 8 | 0.015 | 0.116 | 1.337 | 0.0% | 52 | 0 |
| `spx-test` | `all` | 6,826 | 1,481 | 0.000 | 0.154 | 81 | 0.000 | 0.033 | 1.020 | 0.0% | 1,360 | 0 |
| `spx-test` | `cycle` | 1,134 | 35 | 0.029 | 0.160 | 4 | 0.028 | 0.051 | 0.986 | 0.0% | 35 | 0 |
| `spx-test` | `thin-0.4` | 767 | 45 | 0.049 | 0.702 | 6 | 0.014 | 0.035 | 0.910 | 0.0% | 45 | 0 |
| `spx-2026` | `all` | 13,103 | 3,182 | 0.001 | 0.157 | 352 | 0.001 | 0.041 | 1.085 | 0.0% | 2,950 | 0 |
| `spx-2026` | `cycle` | 2,178 | 52 | 0.046 | 0.195 | 5 | 0.099 | 0.127 | 0.927 | 0.0% | 52 | 0 |
| `spx-2026` | `thin-0.4` | 1,487 | 127 | 0.081 | 0.480 | 17 | 0.021 | 0.167 | 1.149 | 0.0% | 127 | 0 |
| `spx-2023-24` | `all` | 20,841 | 3,911 | 0.001 | 0.178 | 428 | 0.000 | 0.031 | 1.051 | 0.0% | 3,579 | 0 |
| `spx-2023-24` | `cycle` | 3,528 | 23 | 0.014 | 0.082 | 2 | 0.008 | 0.013 | 2.102 | 0.0% | 23 | 0 |
| `spx-2023-24` | `thin-0.4` | 2,351 | 127 | 0.080 | 0.548 | 5 | 0.011 | 0.350 | 1.092 | 0.0% | 127 | 0 |
| `ndx` | `all` | 38,214 | 17,208 | 0.001 | 0.433 | 417 | 0.001 | 0.336 | 3.351 | 0.0% | 14,635 | 0 |
| `ndx` | `cycle` | 7,845 | 722 | 0.103 | 1.317 | 13 | 0.027 | 0.231 | 4.515 | 0.0% | 722 | 0 |
| `ndx` | `thin-0.4` | 5,242 | 1,212 | 0.178 | 1.466 | 35 | 0.030 | 0.420 | 3.643 | 0.0% | 1,212 | 0 |
| `rut` | `all` | 25,199 | 4,305 | 0.005 | 0.377 | 216 | 0.001 | 0.062 | 1.783 | 0.0% | 4,079 | 3 |
| `rut` | `cycle` | 2,616 | 40 | 0.056 | 0.190 | 2 | 0.066 | 0.122 | 4.815 | 0.0% | 40 | 0 |
| `rut` | `thin-0.4` | 5,089 | 192 | 0.127 | 0.729 | 3 | 0.024 | 0.044 | 1.873 | 0.0% | 192 | 0 |
| `btc-2022-24` | `all` | 8,369 | 522 | 0.094 | 1.937 | 10 | 0.021 | 0.089 | 3.876 | 0.0% | 516 | 0 |
| `btc-2022-24` | `thin-0.4` | 3,922 | 39 | 0.552 | 1.539 | 0 | – | – | – | – | 39 | 0 |
| `eth-2022-24` | `all` | 8,165 | 520 | 0.102 | 1.625 | 19 | 0.034 | 0.252 | 4.122 | 0.0% | 514 | 0 |
| `eth-2022-24` | `thin-0.4` | 3,811 | 69 | 0.474 | 2.120 | 0 | – | – | – | – | 69 | 0 |

- **Many more pairs fail, and the falls are as small.** Between quoted strikes 1,632 pairs of the full chains of the indexes fail, against 173 with LSCW. Their median fall is at most 0.001 points in every sample, 152 of the falls are above 0.01, and the largest is 0.34, 12% of its half-spread at most. On the chains `cycle` and `thin-0.4` 100 pairs fail there, by up to 0.42 points and 17% of the half-spread. No fall is above its half-spread.
- **At any strike, thus also beyond the quotes,** the medians of the indexes on `cycle` and `thin-0.4` are 0.01 to 0.18 points, and the largest falls 1.3 and 1.5.
- **What was known before.** The reader named in point 16 had measured 36 surfaces, and another one 56. Both had found 0.34 points on the full chains and 0.42 on `thin-0.4`. The run has no larger ones.
- **The quotes force a fall on three pairs, all of RUT, and all three come from a gap or an error in the quotes.** One is the pair of 4 November 2024 of point 15, with its single quote out of line. The two others are of 24 March 2026, between the expiries of 7, 8 and 10 April. That of 7 April has no quote with −0.17 < k < 0.07 and that of 10 April none with −0.21 < k < 0.08. So the straight line between their quotes, which stands for the smile in this test, runs across the money, far above the fitted smile.

**What point 17 shows.** The numbers are those of the paper, at the tag `paper-evidence-2026-12-27-tables`.

- **The claims.** With blocks of four weeks none of the 54 tests changes its outcome, in any round and with either fit. One line of the secondary results, which look at each year alone, does: with the linear level, the gain of `rays` over `strike` on `thin-0.8` of `ndx` in 2023 is still 10.4%, but its interval then reaches zero.
- **All rows together**, the change of the error from the rule named to `rays`:

| Rule | LSCW | CVI | LSCW, without `spx-2023-24` | LSCW, indexes only |
|---|---|---|---|---|
| `d1` | −0.9% [−1.4%, −0.6%] | −0.8% [−1.2%, −0.5%] | −1.3% [−1.7%, −0.9%] | −0.4% [−0.8%, −0.1%] |
| `d2` | −0.7% [−1.2%, −0.2%] | −0.7% [−1.2%, −0.2%] | −0.4% [−0.9%, +0.0%] | −0.6% [−1.1%, −0.1%] |
| `white` | +4.8% [+3.0%, +6.7%] | +5.0% [+3.1%, +6.9%] | +3.0% [+1.2%, +4.8%] | +5.9% [+3.8%, +8.2%] |
| `shape` | +4.6% [+3.2%, +6.2%] | +4.8% [+3.4%, +6.4%] | +3.3% [+1.8%, +4.8%] | +5.6% [+3.9%, +7.4%] |
| `rays-log` | +4.7% [+3.1%, +6.4%] | +5.1% [+3.4%, +6.8%] | +3.3% [+1.7%, +4.9%] | +5.6% [+3.8%, +7.7%] |
| `strike` | −29.1% [−32.8%, −25.8%] | −28.1% [−31.6%, −24.9%] | −30.0% [−33.8%, −26.5%] | −33.1% [−37.3%, −29.4%] |
| `usual` | −37.0% [−41.3%, −32.9%] | −36.0% [−40.1%, −31.9%] | −37.7% [−42.4%, −32.9%] | −36.4% [−40.6%, −31.9%] |

- So over all rows `rays` is slightly closer to the quotes than averages at equal delta, and about 5% farther than `white`, `shape` and `rays-log`. Only one interval reaches zero, that from `d2` without `spx-2023-24`. The rows of bitcoin and ether, where the rules hardly differ, make the numbers smaller. On the indexes alone they are 6%.
- **The paired tests**, with LSCW: the number of the 20 rows in which `rays` is significantly closer to the quotes than a rule, and in which it is significantly farther.

| Rule | `rays` closer | `rays` farther | Rule | `rays` closer | `rays` farther |
|---|---|---|---|---|---|
| `usual` | 18 | 0 | `d1` | 10 | 6 |
| `strike` | 19 | 0 | `d2` | 10 | 4 |
| `quantiles` | 14 | 1 | `white` | 2 | 11 |
| `diffusion`, `implicit`, `bass`, `blend` | 20 each | 0 | `rays-variance` | 20 | 0 |
| | | | `normal` | 14 | 1 |

- **The tests and the intervals** of the supplement never contradict each other in sign. In 4 of the 180 comparisons with an interval there the interval excludes zero and the test does not reject: `d1` on `cycle` of `spx-2026` and on `thin-0.4` of `rut`, `quantiles` on `monthlies` of `spx-2026`, and `usual` on `monthlies` of `ndx`.
- **By row, from `white` and with LSCW,** the interval is above zero in 11 rows, below it on `cycle` and `monthlies` of `ndx`, and contains it in 7: `cycle` and `monthlies` of `spx-2026`, `thin-0.4` of `ndx` and the four of bitcoin and ether.
- `spx-2026` has 51 weeks and thus 13 blocks, so its intervals are the roughest.

## Another main fit

Decided on 29 December 2026, when every result above was known and the paper was written. **From now on CVI is the main fit of the paper, and LSCW the second one.** Until now it was the other way round.

**Why.** The question of the paper is how to interpolate between fitted smiles, and it should rest on a published method to fit them. LSCW is our own, from a paper that is not published yet and that uses the rule of this one. CVI is published, and the program has fitted it to the same quotes from the first round on. The results are not the reason: they are nearly the same with both fits.

**What stays.** The rule and its level at the money, the other rules, the data, the clocks, the chains, the errors, the claims with their thresholds, and the settings of both fits. Every number with LSCW above stays as it is. The claims were fixed for LSCW, and their outcomes with LSCW are those that count as tests on new data. With CVI they are the same tests of a second fit, whose outcomes we knew when we decided this, except for those named below. The paper says so.

**What we knew with CVI**, from the final run. Of the claims on the data of their own round, those that fail with CVI are (a) on `spx-2023-24` with both sparse chains, (3c) on the full chain of both coins and (4c) on RUT. All others that had been evaluated hold. LSCW fails on the same ones, and also on (3a).

**What had not been computed with CVI**, and is computed now, after this text is committed:

1. **Claim (d)**, that the clock matters more than the rule: `one-out` on `spx-2023-24`, `rays` with the linear level. It passes if the error in trading time is at most half of that in calendar time, on the same days. The runs had calendar time on the indexes with LSCW only. The same comparison on the other index data has no pass rule, as before.
2. **Claim (3a)**, that slower weekends help on the coins: `rays` with the new level, full chain within two weeks, on `btc-2022-24` and on `eth-2022-24`. It passes if the mean error is at least 10% lower than in calendar time and the 95% interval of the difference is below zero. The fits exist, but the claim was not evaluated on them.
3. **Claim (4e)**, that the local volatility of a sparse chain is closer to that of the full chain: `thin-0.4` and `thin-0.8` beyond two weeks, on `ndx` and on `rut`, on all days and from 1 July 2025 on. It passes if the mean error is at least 10% lower than with the usual rule and the 95% interval of the difference is below zero. The full chain and the sparse ones are both fitted by CVI. The error is the one defined in the fourth round.
4. **Without a pass rule:** the local volatility on the other data sets and on the single stocks, the prices in money on `spx-2026` and `spx-2023-24`, the options out of the money of the single stocks, and the falls of the total variance of `white` on the single stocks (points 14 and 15).

The intervals of the claims resample single weeks, as before. We report every outcome, passed or not, and nothing is chosen after it.

**The repair, in numbers.** The library changes smiles that fail its certificate, as little as needed, until they pass, and refuses them otherwise. The paper did not say how often, nor by how much. It now does, for CVI. *How often* is the share of the days whose smiles needed at least one step of the repair, on the chain that hides nothing, for each data set. *By how much* is measured on every day of `spx-2026`, on the same chain: at each quote that the fit uses, the distance between the implied volatility of the smile before the repair and after it. We give its median and its 95% and 99% quantiles over all quotes of all days, in basis points, those of the unchanged smiles included, and the largest.

### Results of the new runs

Run on 29 December 2026 at bd394da, after the text above was committed. Every number with LSCW, and every one with CVI on single stocks and on `spx-2026`, came out again bit for bit where both runs have it. On the other index data the mean errors with CVI differ by at most 5·10⁻⁶ half-spreads, because the machine was another one.

| Claim | Data | CVI: error / against | Change | Holds with CVI | Change with LSCW | Holds with LSCW |
|---|---|---|---|---|---|---|
| (d) trading against calendar time | `spx-2023-24` | 0.083 / 0.256 | −68% | yes | −70% | yes |
| (3a) slower weekends | `btc-2022-24` | 0.598 / 0.604 | −1% | **no** | −2% | **no** |
| (3a) | `eth-2022-24` | 0.611 / 0.593 | +3% | **no** | +2% | **no** |
| (4e) local volatility, `thin-0.4` | `ndx` | 0.90 / 0.96 | −7.0% | **no** | −13.6% | yes |
| (4e), `thin-0.8` | `ndx` | 1.06 / 1.38 | −22.8% | yes | −31.8% | yes |
| (4e), `thin-0.4` | `rut` | 0.67 / 0.74 | −8.6% | **no** | −12.2% | yes |
| (4e), `thin-0.8` | `rut` | 0.92 / 1.11 | −17.2% | yes | −19.6% | yes |

- **Claim (4e) fails with CVI on `thin-0.4` of both indexes.** The local volatility along rays is closer than with the usual rule, and both intervals are below zero, but the gains are smaller than the 10% that we had asked for. From July 2025 on they are 7.3% on `ndx`, which fails too, and 11.4% on `rut`, which passes. With LSCW both pass, on all days and from July 2025 on.
- **So with CVI nine of the 54 tests fail**, those of five claims, against seven of four claims with LSCW. No other outcome differs.
- **The gain in the local volatility is smaller with CVI on the indexes.** On `cycle` it is 9% to 22% instead of 17% to 37%, and on the sparse chains 7% to 35% instead of 12% to 38%. On `monthlies` of `spx-2023-24` and of `spx-2026` the intervals reach zero.
- **Clocks.** On all six index data sets the error in trading time is 20% to 38% of that in calendar time.
- **Products.** The differences between the rules are nearly those with LSCW.
- **Single stocks, options out of the money.** `rays` beats `strike` in all four comparisons that were claims on calls, by 12%, 26%, 20% and 34%, with intervals below zero (*next* and *ends* before results, then on ordinary days).
- **Single stocks, local volatility on `monthly`.** With the linear level `rays` comes as close to that of the full chain as the usual rule: the change is +0.4% [−0.3%, +1.0%] before results and −0.7% [−1.8%, +0.4%] on ordinary days. With the power of time it is 13% [10%, 17%] farther than the usual rule before results. With LSCW it was farther before results with both, by 9% and 24%.
- **Single stocks, `white`.** Its total variance falls between quoted strikes for 799 of 9,960 pairs, against 304 of 9,991 with LSCW. With CVI this is as frequent on ordinary days (306 of 3,940) as before results (493 of 6,020), so what point 14 says about the announcement is true with LSCW only, where 300 of the 304 pairs come before results. The largest fall is 1.9 points instead of 9.7, and none is larger than half the spread where both sides of it have a volatility.
- **The repair.** On the chain that hides nothing, some smile needs it on every day of SPX and of `ndx`, on 99.5% of the days of `rut`, on 47% of `btc-2022-24` and on 43% of `eth-2022-24`. On `spx-2026` the change at a quote is below 0.0001 basis points in the median, 0.13 at the 95% quantile, 2.6 at the 99% quantile and 183 at most, over 3.1 million quotes. 39% of the 13,345 smiles change by more than one basis point at some quote.

## A third fit: raw SVI

Decided on 29 December 2026, when every result above was known. SVI is the smile that many desks fit, so we repeat the main comparisons with it. The question is one only: **does the paper reach the same conclusions with SVI as with CVI?** The two fits before agree on them.

**The fit.** `fit_svi` (`src/experiments/benchmark/svi.py`) fits a raw SVI smile to each expiry on its own, without butterfly arbitrage, and then changes consecutive smiles that cross as little as needed to put them in order. It has no setting chosen on the errors of the rules. It was written and tried on the development data only (`spx-dev`, `crypto-dev`), and stays as it is from here on.

**What we know from the development data.** SVI has five parameters for each expiry and is farther from the quotes than CVI: its median distance from the mid is 26 to 27 basis points on `spx-dev`, where that of CVI is 13. This error is there with every rule, so the gains are smaller. Beyond two weeks the error of `rays` is 11% below that of the usual rule on `cycle` and 33% below on `thin-0.8`, against 53% and 54% with CVI. All 15,844 smiles satisfy the conditions of the theorems.

**What is run.** The four index data sets of the paper's tables (`spx-2023-24`, `spx-2026`, `ndx`, `rut`), and `btc-2022-24` and `eth-2022-24`, with the same quotes, clocks, chains, rules, levels at the money and errors as the main results with CVI.

**The same conclusions** means all four of these, beyond two weeks as in the tables of the paper:

1. **The conditions.** Every smile satisfies the condition for averages of V or the one for averages of V² at every strike.
2. **The usual rule** (`strike` with the linear level). On the indexes the mean errors of `rays` and of `rays-variance`, with the level a power of time, are below that of the usual rule in all twelve cases with few expiries: `cycle`, `thin-0.4` and `thin-0.8` on four data sets.
3. **The other rules with a guarantee.** In the same twelve cases the mean error of each of `blend`, `implicit`, `diffusion` and `bass` is above that of the usual rule, and so of `rays`. `quantiles` is close to `rays` in some cases with CVI too, so it has no pass rule.
4. **The cost of the guarantee.** Over the rows of the paper's table on this cost, the error of `rays` is on average at most 10% above that of each of `d1`, `d2` and `white`.

We make no claim on the size of the gains, which we expect to be smaller than with CVI, on `monthly`, where the usual rule is close to ours with CVI too, or on the coins. The Diebold–Mariano tests of the paper are reported in every case. If one of the four fails, the paper says so, and nothing in the fit or in the comparison is changed to repair it.

### Results with raw SVI

Run on 29 December 2026 at a56d83b, after the text above was committed (e863ee1) and pushed. The errors by day come from `svi_report.py`, with the functions of the other fits. CVI and LSCW are on the same days as SVI here.

**The conclusions are the same: all four points hold.**

| Point | SVI | CVI | LSCW |
|---|---|---|---|
| 1. Smiles that meet neither condition | 0 of 289,257 | 0 | 0 |
| 2. Cases of 12 in which both averages along rays beat the usual rule | 12 | 12 | 12 |
| – their change from the usual rule, V | −11% to −49% | −14% to −63% | −15% to −64% |
| – the same, V² | −7% to −44% | −10% to −55% | −10% to −56% |
| 3. Errors of `blend`, `implicit`, `diffusion`, `bass` over that of the usual rule | 1.3 to 5.4 | 1.4 to 5.7 | 1.4 to 5.9 |
| 4. Change of `rays` over all rows, from `d1` | −0.6% | −0.8% | −0.9% |
| – from `d2` | −0.8% | −0.7% | −0.7% |
| – from `white` | +2.7% | +5.0% | +4.8% |

Mean errors with SVI beyond two weeks, in half-spreads, and the changes from the usual rule with each fit:

| Data | Chain | `rays` | usual rule | V: SVI | V: CVI | V: LSCW | V²: SVI | V²: CVI | V²: LSCW |
|---|---|---|---|---|---|---|---|---|---|
| `spx-2023-24` | cycle | 0.826 | 0.988 | −16% | −30% | −30% | −10% | −15% | −16% |
| `spx-2023-24` | monthlies | 0.754 | 0.795 | −5% | −7% | −8% | −1% | +8% | +8% |
| `spx-2023-24` | thin-0.4 | 0.879 | 1.049 | −16% | −35% | −36% | −11% | −26% | −27% |
| `spx-2023-24` | thin-0.8 | 1.484 | 2.669 | −44% | −54% | −55% | −33% | −40% | −42% |
| `spx-2026` | cycle | 1.235 | 1.487 | −17% | −59% | −59% | −14% | −48% | −49% |
| `spx-2026` | monthlies | 1.287 | 1.372 | −6% | −36% | −37% | −4% | −20% | −22% |
| `spx-2026` | thin-0.4 | 1.244 | 1.445 | −14% | −49% | −49% | −11% | −39% | −39% |
| `spx-2026` | thin-0.8 | 1.735 | 3.398 | −49% | −63% | −64% | −44% | −55% | −56% |
| `ndx` | cycle | 0.466 | 0.546 | −15% | −26% | −26% | −12% | −22% | −23% |
| `ndx` | monthlies | 0.416 | 0.449 | −7% | −16% | −16% | −5% | −12% | −13% |
| `ndx` | thin-0.4 | 0.573 | 0.685 | −16% | −22% | −29% | −13% | −19% | −27% |
| `ndx` | thin-0.8 | 1.057 | 1.726 | −39% | −44% | −47% | −32% | −35% | −40% |
| `rut` | cycle | 0.218 | 0.261 | −16% | −22% | −23% | −11% | −15% | −16% |
| `rut` | monthlies | 0.177 | 0.200 | −12% | −17% | −18% | −7% | −10% | −11% |
| `rut` | thin-0.4 | 0.236 | 0.265 | −11% | −14% | −15% | −7% | −10% | −10% |
| `rut` | thin-0.8 | 0.511 | 0.702 | −27% | −31% | −33% | −16% | −17% | −19% |
| `btc-2022-24` | thin-0.4 | 0.590 | 0.859 | −31% | −33% | −33% | −29% | −31% | −32% |
| `btc-2022-24` | thin-0.8 | 1.092 | 2.170 | −50% | −51% | −51% | −48% | −49% | −49% |
| `eth-2022-24` | thin-0.4 | 0.634 | 0.826 | −23% | −27% | −27% | −20% | −25% | −25% |
| `eth-2022-24` | thin-0.8 | 1.300 | 2.281 | −43% | −45% | −45% | −40% | −42% | −43% |

- **The gains are smaller with SVI, most of all on SPX in 2026**, where they are 17% instead of 59% on `cycle`. SVI is farthest from the quotes there: its smile is inside the spread for 36% of the quotes that it is fitted to, against 99.9% with CVI, and its median distance from the mid is 16 basis points against 1, over all quotes beyond two weeks. On the other data sets the smile is inside for 58% to 96%. (The 26 to 27 basis points for `spx-dev` above, and the 13 of CVI, are means over the expiries of the median of each one.)
- **Tests.** With SVI, `rays` is significantly closer than the usual rule in 18 of the 20 rows, against 17 with CVI. The other two are `monthlies` of `ndx` and `rut`. For `rays-variance` the test is not significant on `cycle` of `rut`. No difference between `rays` and another rule that is significant with CVI is significant with the other sign.
- **The pairs of smiles.** The theorem on averages of V needs the same one of its two conditions for both smiles on every ray. 396 of 263,585 pairs fail that, on rays beyond the quotes. There, too, no average of V has a negative density.
- **Fits refused by the check:** 202 of 25,874, of which 158 of 6,995 on `ndx`, most often because two smiles still cross somewhere. All the comparisons leave out these days and chains. On `ndx` they are 25 of 876 days for `monthlies` and 16 for `thin-0.4`, and without them no mean error with CVI changes by more than 0.007.
- **Crossings.** With all expiries kept, 57% to 64% of the pairs of neighboring smiles of the indexes cross at some strike after the first step, and 36% of those of the coins. The second step changes the volatility at a quote by 0.6 to 2.1 basis points in the median, by 18 to 63 at the 95% quantile and by 65 to 266 at the 99% quantile.

## The fits as published

Decided on 29 December 2026, when every result above was known. The paper now takes its smiles from two published methods, **as they come out of the fit**: CVI (Deschâtres 2026) with the settings of its paper, the main fit, and raw SVI with one fit for each expiry, the second fit.

**Why.** Three things in the runs so far come from another paper of ours: the check of a day's smiles for arbitrage, the change of smiles that fail it, and the smoothing spline. This paper should stand on its own, and a reader should be able to repeat it with published fits. So no smile is checked, changed or refused any more, smiles of SVI that cross stay as they are, and the spline is not run again.

**What we know from a trial.** On the same day we scored 19 to 41 days of each of the six data sets of the main tables, with and without the check. With CVI no gain over the usual rule changes by more than 0.1 percentage points. With SVI the largest change is 3.2 points, for `rays` on `monthlies` of `ndx`, from 4.2% to 7.4%. Part of it comes from days that the check had refused and that now count: on the same days the largest change is 1.7 points. Both averages along rays beat the usual rule on every chain with few expiries, with both fits. Between 3% and 31% of the smiles of CVI have a slightly negative density at some strike, and no smile of SVI has one. Neighboring smiles of SVI cross at some strike for 23% to 45% of the pairs.

**What is run.** Everything that the paper reads, for both fits and `none`: all data sets of indexes and coins, those of development and test included, the conditions and falls of `rules_log.py`, the local volatilities, the products, and the single stocks. The quotes, clocks, chains, rules, levels, errors and tests are the same. `library`, the surface of the other paper, is not scored any more; it repeated `rays`.

**The claims** of the five rounds, their thresholds and the four conclusions of the section before stay as they are, and every outcome is reported below, whatever it is. The claims were fixed with the spline, and its results stay in the sections above. The second fit has no claims of its own. Its outcomes are reported next to those of CVI, as before.

**How the arbitrage of a rule is counted.** A fitted smile can now have arbitrage of its own, which is not the rule's fault. So a rule counts as failing only at places where the two smiles have none:

- a negative density counts at the strikes, or on the ray, that are averaged only if the densities of both smiles are not negative there;
- a total variance that falls in time counts only if, in addition, the later smile is not below the earlier one at either of the two strikes that are averaged.

This is what the theorems say, ray by ray. On a ray on which the two smiles are in order, averages along rays never fall in time. So the part of the claims on arbitrage (c, 2d, 3d, 4d) asks for the condition of the theorem on every pair, and for no negative density in this sense.

**Only between the quotes.** Decided on the evening of 29 December 2026, after the runs above. The claims 2d and 4d were fixed for every strike, and with CVI as published they fail there: the condition of the theorem fails for 9 of the 38,881 pairs of `spx-2026` and for 52 of the 117,706 pairs of `ndx`, of which 39 of the 91,765 are in trading time. In all of them one of the two smiles has a negative total variance at some strike, so it has no volatility there. CVI rules this out only at the strikes of its constraints, and for the first expiry only; the later ones rely on the order of the smiles, which it imposes on a part of the strikes. There are 41 such smiles, 9 on `spx-2026` and 32 on `ndx`, on 11 days. All are negative on the call side, near the last knot, which for most expiries lies far beyond the last quote.

So from here on, the conditions and the arbitrage of every rule count only where both smiles of a pair have quotes: on the rays between the quotes of both for averages along rays, and at the strikes that are averaged for the other rules. Seven of the 41 smiles are negative between their own first and last quote. There the volatility falls to zero before the last quote, so the quotes meet every ray on this side, and the last quote of the neighbor is the limit. This choice came after we had seen where the claims fail. We report both counts for every claim on arbitrage, also for those that hold.

**Without a value.** Where a rule does not converge between two smiles, or a local volatility is not defined because the total variance falls, the programs do what they did before: the day does not count for this rule, and the local volatility counts as zero. We report how often this happens.

### Results with the fits as published

Run on 29 December 2026 at 55b8d35, all data sets and all rules, after the text above was committed. An earlier run at 0f37f96 had shown an error of the program: where a smile of CVI has a negative total variance, some rules gave a wrong price, for example averages along rays a price of zero. 55b8d35 corrects this, and only its results are used. On all days without such a smile both runs give the same errors. RUT ran on another machine than the rest, and there the error of a day with CVI differs by at most 0.006 half-spreads between the two runs, and no mean by more than 0.00001. With SVI only the means of `bass` differ, by at most 0.003.

**The gains hardly move with CVI.** Between the run with checked smiles and this one, the change of `rays` and of `rays-variance` from the usual rule moves by less than 0.07 percentage points on every chain of the paper's main table. With SVI it moves by at most 1.6 points for `rays` and 3.1 for `rays-variance`, both on `thin-0.4` of `ndx`, and by less than 1.2 points elsewhere.

**The claims.** With CVI nine of the 54 tests fail, the same nine as with checked smiles. With SVI 13 fail: these nine, and four more, (d), (4b) on `thin-0.4` of `rut` with the new level, and two of the claims on single stocks. In the table the changes from 1 July 2025 on are in parentheses, and a claim of the fourth round holds if it holds on both. For (b), (2c) and (4c) the second number is the difference in half-spreads, which the claim is about. With blocks of four weeks instead of single weeks every test has the same outcome.

| Claim | Data | Chain | CVI: change | Holds | SVI: change | Holds |
|---|---|---|---|---|---|---|
| (a) | `spx-2023-24` | thin-0.4 | +5.9% | **no** | +4.6% | **no** |
| (a) | `spx-2023-24` | thin-0.8 | +13.5% | **no** | +15.1% | **no** |
| (a) | `eth-test` | thin-0.8 | −27.6% | yes | −20.2% | yes |
| (b) | `spx-2023-24` | full chain | −0.9%, −0.0007 | yes | −0.1%, −0.0007 | yes |
| (b) | `eth-test` | full chain | −18.3%, −0.0608 | yes | −15.9%, −0.0587 | yes |
| (d) | `spx-2023-24` | full chain | −67.6% | yes | −22.0% | **no** |
| (2a) | `spx-2026` | thin-0.4 | −48.7% | yes | −13.9% | yes |
| (2a) | `spx-2026` | thin-0.8 | −63.4% | yes | −49.0% | yes |
| (2a) | `btc-test` | thin-0.8 | −69.6% | yes | −68.7% | yes |
| (2b) | `spx-2026` | thin-0.4 | −54.9% | yes | −18.5% | yes |
| (2b) | `spx-2026` | thin-0.8 | −63.8% | yes | −52.6% | yes |
| (2b) | `btc-test` | thin-0.8 | −30.4% | yes | −27.2% | yes |
| (2c) | `spx-2026` | full chain | −6.8%, −0.0046 | yes | −0.1%, −0.0010 | yes |
| (2c) | `btc-test` | full chain | −55.2%, −0.7595 | yes | −51.9%, −0.7546 | yes |
| (3a) | `btc-2022-24` | full chain | −0.9% | **no** | −0.9% | **no** |
| (3a) | `eth-2022-24` | full chain | +3.0% | **no** | +3.0% | **no** |
| (3b) | `btc-2022-24` | full chain | −37.7% | yes | −35.7% | yes |
| (3b) | `btc-2022-24` | thin-0.8 | −47.1% | yes | −46.1% | yes |
| (3b) | `eth-2022-24` | full chain | −29.2% | yes | −26.9% | yes |
| (3b) | `eth-2022-24` | thin-0.8 | −41.2% | yes | −39.1% | yes |
| (3c) | `btc-2022-24` | full chain | −7.1% | **no** | −5.6% | **no** |
| (3c) | `btc-2022-24` | thin-0.8 | −17.3% | yes | −14.9% | yes |
| (3c) | `eth-2022-24` | full chain | −8.4% | **no** | −6.3% | **no** |
| (3c) | `eth-2022-24` | thin-0.8 | −14.7% | yes | −11.7% | yes |
| (4a) | `ndx` | thin-0.4 | −21.9% (−22.5%) | yes | −18.0% (−18.0%) | yes |
| (4a) | `ndx` | thin-0.8 | −43.4% (−43.2%) | yes | −39.0% (−38.8%) | yes |
| (4a) | `rut` | thin-0.4 | −14.6% (−23.1%) | yes | −11.7% (−18.4%) | yes |
| (4a) | `rut` | thin-0.8 | −30.9% (−44.4%) | yes | −27.4% (−42.0%) | yes |
| (4b) | `ndx` | thin-0.4, new level | −21.7% (−26.4%) | yes | −18.9% (−22.2%) | yes |
| (4b) | `ndx` | thin-0.8, new level | −40.9% (−47.1%) | yes | −37.5% (−43.9%) | yes |
| (4b) | `ndx` | thin-0.4, own level | −40.8% (−48.5%) | yes | −28.3% (−31.9%) | yes |
| (4b) | `ndx` | thin-0.8, own level | −71.6% (−76.7%) | yes | −58.5% (−63.4%) | yes |
| (4b) | `rut` | thin-0.4, new level | −10.3% (−19.1%) | yes | −8.5% (−15.6%) | **no** |
| (4b) | `rut` | thin-0.8, new level | −27.1% (−41.3%) | yes | −24.4% (−40.1%) | yes |
| (4b) | `rut` | thin-0.4, own level | −28.3% (−27.4%) | yes | −11.2% (−18.0%) | yes |
| (4b) | `rut` | thin-0.8, own level | −60.7% (−62.5%) | yes | −43.0% (−53.6%) | yes |
| (4c) | `ndx` | full chain | −3.3% (−4.8%), −0.0065 | yes | −2.9% (−3.6%), −0.0134 | yes |
| (4c) | `rut` | full chain | +5.3% (+0.7%), +0.0051 | **no** | +3.5% (+0.4%), +0.0059 | **no** |
| (4e) | `ndx` | thin-0.4 | −6.8% (−7.1%) | **no** | −0.3% (−2.7%) | **no** |
| (4e) | `ndx` | thin-0.8 | −22.5% (−25.5%) | yes | −12.0% (−18.7%) | yes |
| (4e) | `rut` | thin-0.4 | −8.5% (−11.3%) | **no** | −3.9% (−6.5%) | **no** |
| (4e) | `rut` | thin-0.8 | −17.2% (−22.5%) | yes | −12.7% (−16.8%) | yes |
| (5) | single stocks | before, next | −12.6% | yes | +0.6% | **no** |
| (5) | single stocks | before, ends | −23.8% | yes | −14.8% | yes |
| (5) | single stocks | ordinary, next | −23.5% | yes | −9.6% | **no** |
| (5) | single stocks | ordinary, ends | −36.0% | yes | −17.8% | yes |

**The claims on arbitrage**, (c), (2d), (3d) and (4d), with both counts. A pair counts once for each chain and each clock in which it occurs. No average of V along rays has a negative density at a place where the two smiles have none, between the quotes or beyond, with either fit. So the claims hold or fail by the condition of the theorem:

| Claim | Data | Pairs | CVI: condition fails between the quotes | At every strike | SVI: between the quotes | At every strike |
|---|---|---|---|---|---|---|
| (c) | `spx-2023-24` | 61,923 | 0 | 0 | 0 | 181 |
| (c) | `eth-test` | 3,772 | 0 | 0 | 0 | 0 |
| (2d) | `spx-2026` | 38,881 | 0 | **9** | 0 | 145 |
| (2d) | `btc-test` | 3,733 | 0 | 0 | 0 | 0 |
| (3d) | `btc-2022-24` | 40,624 | 0 | 0 | 0 | 28 |
| (3d) | `eth-2022-24` | 39,462 | 0 | 0 | 0 | 80 |
| (4d) | `ndx` | 117,706 | 0 | **52** | 0 | 2,451 |
| (4d) | `rut` | 76,780 | 0 | 0 | 0 | 1,032 |

- **Between the quotes all four claims hold**, with both fits. V² − kVV′ is at most 1.5 there with CVI and 1.8 with SVI, on all data sets of indexes and coins, and 0.7 on single stocks.
- **At every strike (2d) and (4d) fail with CVI**, and all four fail with SVI. A single smile of SVI satisfies one of the two conditions of the theorem at every strike, but the theorem asks both smiles of a pair for the same one on each ray.
- **Single stocks**, on which we made no claim of this kind: the condition fails for 21 of 9,989 pairs (9,983 in the tables of the paper, because six pairs occur in two chains) with CVI at every strike, for 445 with SVI, and for none between the quotes.

**The four conclusions with SVI** of the section before hold:

1. Every one of the 336,717 smiles of the indexes and the coins satisfies one of the two conditions of the theorem, and that for averages of V².
2. `rays` and `rays-variance` beat the usual rule in all twelve cases, by 12% to 49% and by 8% to 44%.
3. `blend`, `implicit`, `diffusion` and `bass` have 1.3 to 5.3 times the error of the usual rule in the same cases, also on the days that `bass` prices.
4. The error of `rays` is on average 0.6% below that of `d1`, 0.8% below that of `d2` and 2.5% above that of `white`.

**The other rules.** Between the quotes, over both fits, the usual rule fails for 71 of the 228,167 pairs, `d1` or `d2` for 35, and `rays`, `rays-variance` and `rays-log` for none. Between all expiries of an index `white` fails on 41% to 93% of the days with CVI and on 20% to 100% with SVI. With checked smiles, and counted at every strike, it was 97% to 100% with CVI. Its total variance falls for 3.1% of the pairs there with CVI and for 5.7% with SVI. On all chains of the indexes the implied volatility at the later date is at most 41 basis points too low with CVI and 70 with SVI, both on `thin-0.8`, and always by less than half the spread. The quotes force a fall for four pairs with either fit. On `rut` of 4 November 2024 the reason is a single quote out of line, on the others a gap in the quotes of an expiry.

**A finer search for falls.** A fall of the total variance often lies on a sliver of strikes, next to one where two smiles meet, and the search of `rules` misses some of these. `rules_log.py` missed more of them: 2.4% of the pairs of the indexes with CVI and 3.1% with SVI, in place of the numbers above. A reader of our texts noticed that the two counts disagreed. Since the night to 30 December 2026 `rules_log.py` finds the ends of every interval of strikes on which the two smiles have no arbitrage, and looks inside all of them. It finds every fall that `rules` has found, and 636 more, counted by pair, chain and fit, none larger than 0.2 basis points. The counts of failures of `white` in the paper take both.

**Without a value.**

- `bass` has no price at 1,266 of the 147,057 hidden expiries of the paper's table with CVI, on up to 12% of the days of a chain. On the days that it prices, the order of the rules is the same in every row. With SVI it has none on up to 36% of the days in the twelve cases, and there the order changes only on `thin-0.4` of `ndx`, where `bass` still comes behind the usual rule.
- `diffusion` and `implicit` have no price on less than 1% of the days with CVI. With SVI `diffusion` has none on up to 20% of the days.
- The local volatility of the smiles fitted to all expiries is not defined at 12 of the 572,875 points of the six main data sets with CVI, and at 2,120 with SVI. On single stocks this is so at 3 of 16,025 points with CVI and at 429 with SVI.
- **The call that starts at a hidden expiry.** Its price needs a local volatility at every node of a grid up to the next kept expiry. Where a density was negative there, a rule had no price. Where the total variance fell in time, the program went on and gave wrong ones, among them negative volatilities. Such a surface has no price now, either, and the products of `spx-2026` and `spx-2023-24` were computed again. So in the comparison of `rays` with the usual rule 22% and 38% of the hidden expiries of the two full chains have no price, and 8% and 20% on `thin-0.4`. No other price changes.
- **The skew.** Its error is relative (deviation 2), so it says nothing where the skew is practically zero. On `rut` of 14 December 2026 the smiles of five expiries have a slope at the money of about −6·10⁻¹⁰ with CVI. We now leave out all smiles whose slope is less than 1% of the median size on the data set, for the exponent γ, too. We chose this bound after we had seen the tables, and it is the same for all data sets and rules. On `rut` it takes out 67 of the 20,349 hidden expiries of the sparse chains. Another 705 never had an error of the skew, because a slope there or at a neighbor is not negative or V(0) is not between its values at the neighbors, and the captions now say so. The bound lowers the mean error of `rays` within two weeks from 12.3% to 8.7% on `thin-0.4`, and on `thin-0.8` from more than a million percent to 15.7%.
- Four of the 4,720 chains of single stocks, on two closes, have no fit, with either method: a call is so deep in the money that neither its bid nor its ask has an implied volatility.

## Deviations

1. **Index closes of 2023.** Decided on 24 December 2026, before the option quotes were requested (the access test above apart). ThetaData's free plan has option chains from June 2023 but the index from January 2024 only. The closes of June to December 2023 come from FRED's series SP500 instead, with 3 July and 24 November 2023 as early closes. The two sources agree to the cent on all 502 trading days of 2024 and 2025. The close decides only which side of a strike is read, put or call, and which strikes near the money give the forward. As a check, the claims are also reported for 2023 and 2024 apart.
2. **The skew's error.** Added to the secondary results of the second round at 23:42 on 24 December 2026, while the SPX chains of 2026 were being downloaded and before any of them was read. It explains the prediction and changes no claim.
3. **One more table.** Added to the report on 25 December 2026, after the results of the second round: the error of every rule beyond two weeks, all with the new level, and the usual rule next to them. The paper uses it, and it changes no claim. The report was then made again on another machine, and every number agreed to ten digits.
4. **Two days of the money part.** Its first run, started at 00:46 on 25 December 2026 at commit 7d59970, stopped after 273 days at the full chain of 9 July 2024, whose fit the library refuses. No result had been seen: the prices are written at the end, and the log only counts them. The program now leaves out what the main evaluation leaves out: this fit, and 31 December 2024, on which two expiries fall at one trading time. It then ran again from the first day.

5. **What the review of the paper asked for.** Decided on 25 December 2026, when the results of the first three rounds and of the money part were known. So nothing here is a claim, and nothing here changes the rule or its level. On the data scored so far, the tables also give:
   - four more rules: averages of normal volatility along rays, one implicit time step between the two expiries (Andreasen and Huge), a local volatility that is constant in time between them, and the Bass model;
   - for every rule, the number of gaps in which it has a negative density at some weight, and the largest V² − kVV′ up to the last ray on which one of the two smiles is not straight. The 4.8 of the third round only looked between the end knots;
   - the errors in volatility points, and the share of the hidden quotes whose spread contains the model price;
   - the errors of rays and of fixed strike without any fit, with straight lines through the mid quotes of the two neighbors;
   - both clocks for the two coins;
   - the local volatility of the sparse chains against that of the full chain, as defined in the fourth round;
   - SPX from July to December 2025 (`spx-test`). It was left out so far because it had served before: the library's own benchmark had scored its fits there and, on the full chain in calendar time, averages along rays with both levels. It had no part in the choice of the rule or of the level.

   The old and the new numbers will come from one run of everything at one commit. The claims must come out as reported here.
6. **The check of the theorem's condition.** The proof of the theorem became stronger after the review. It now asks that on every ray both smiles satisfy V² − kVV′ ≤ 24, or both are on straight wings, and the program checks just this. Before, it asked for one condition more. On all 1,996 pairs of neighbors of 16 days of the earlier rounds, both checks give the same answer.
7. **A day without a forward.** On 25 April 2024 the source has so few quotes on the Nasdaq-100 that no expiry gives a forward. This day is left out. We found it on 25 December 2026 after the download, from counts only, before any error of a rule on the new markets was computed.
8. **Two closes of single stocks, and a second run.** The first run of the fifth round scored neither NFLX on 17 July 2024 nor ANET on 12 February 2024. One of the rules that carry no claim, the local volatility that is constant in time, met a number there that is not defined, and the program then dropped the whole close instead of this one rule. We found it after the run, in its log, corrected it (e11a1db), and ran the round again. Every row of the first run came out the same, bit for bit, and the two closes were added. All claims have the outcome that they had before, and no change moved by more than 0.03 percentage points. On three pairs of the two closes the condition of the theorem fails with CVI, so 11 pairs do instead of 8. The other data sets were not run again, because this error did not occur there.
9. **The claims of the fifth round without TSLA.** Computed on 25 December 2026 after the results, because the table by name showed how much of the gain comes from this name. It changes no claim.
10. **SPX records at strikes that no contract has.** Decided on 26 December 2026, after all results. The strikes of SPX options are multiples of 5 points, like those of NDX and RUT, but the program left out records at other strikes for those two only (see the fourth round). Now it leaves them out for SPX too, for every rule and every fit. The reason is the list of contracts and not the errors. We knew, however, that one of the two days raises the errors.
   - **Days.** Of all 895 SPX snapshots two have such records: 9 July 2024 (4,927 of 27,776, of which 4,892 have a bid) and 16 August 2023 (38 of 19,560, of which 18 have a bid). Both are in `spx-2023-24`.
   - **Effect on the fits.** The library refused most fits of 9 July 2024 because of these records. Without them it accepts all of them, so the day now counts on every chain. The version of 25 December tried for half an hour to repair these fits, and accepted those of `monthlies` and `thin-0.8`, on which it had to make 30 and 12 repair steps.
   - **Errors** beyond two weeks with LSCW, the usual rule / `strike` / `rays`, the last two with the level a power of time. *Published* is the run of the tag, and *additions* the run of 25 December for the additions below. A dash is a day without a fit.

   | Chain | 9 July 2024: published | additions | without the records | 16 August 2023: before | without the records | Mean of `spx-2023-24`: published | additions | without the records |
   |---|---|---|---|---|---|---|---|---|
   | `one-out` | – | – | 0.080 / 0.076 / 0.078 | 0.001 / 0.001 / 0.000 | 0.001 / 0.001 / 0.000 | 0.056 / 0.056 / 0.053 | 0.056 / 0.056 / 0.053 | 0.057 / 0.056 / 0.053 |
   | `monthlies` | – | 30.032 / 30.797 / 30.704 | 0.883 / 0.844 / 0.751 | 0.187 / 0.206 / 0.140 | 0.187 / 0.206 / 0.140 | 0.313 / 0.277 / 0.289 | 0.389 / 0.355 / 0.367 | 0.314 / 0.279 / 0.290 |
   | `thin-0.4` | 5.511 / 5.537 / 5.234 | 5.511 / 5.537 / 5.234 | 0.849 / 1.267 / 0.837 | 0.413 / 0.392 / 0.245 | 0.404 / 0.382 / 0.235 | 0.633 / 0.598 / 0.404 | 0.633 / 0.598 / 0.404 | 0.621 / 0.587 / 0.393 |
   | `thin-0.8` | – | 33.626 / 35.881 / 35.409 | 3.090 / 3.539 / 0.825 | 2.613 / 2.288 / 0.672 | 2.613 / 2.288 / 0.672 | 2.542 / 2.101 / 1.154 | 2.621 / 2.188 / 1.242 | 2.544 / 2.105 / 1.153 |
   - The numbers of the tag stay as they are. The next run of everything uses the filter.
11. **The forwards of the coins.** The section "Data" says that all forwards come from put-call parity. For bitcoin and ether the program takes the quoted future of the same expiry where there is one, which is so for 59% to 68% of the expiries, depending on the data set, and put-call parity elsewhere. It did so in every round. A reader of the paper found the difference on 26 December 2026. The text was wrong and not the program, and no number changes.

## Reproducibility

Checked on 25 December 2026, on 34 days spread over `spx-2023-24`, `spx-2026` and the coins' data of 2022 to 2025:

- **Another machine.** With LSCW, the fit of the main results, the errors computed on a second machine agree with the stored ones to nine digits. With CVI the fits depend slightly on the machine: the error of a day changes by at most 0.004 half-spreads. The run of everything at one commit compared all days: with CVI the error of a day changes by more than 0.004 for about 0.2% of the days, chains and rules, by at most 0.05, and by up to 0.21 for `library`. The mean over the days of a data set changes by less than 0.001. We ran four of the days with the largest changes again on another computer, with the program of today and with the one of the third round. Both give the numbers of the new run, digit for digit. So the program is not the reason, and the machine of the earlier run is the likely one.
- **The library of #13 at f326d8c.** It gives the same tables as the older version used here (34d061d), bit for bit.
- **The final library of #13 (e3f137a).** Its own surface averages volatility along rays now, so there `library` repeats `rays`. We compared the errors of `rays`, `strike` and `rays-log` on the 34 days, on 40 more of SPX and on all closes of the single stocks. With the settings of the first fit (a prior of 3 and at most six steps), the error of a day with LSCW changes by at most 0.002 half-spreads on SPX and the coins and by 0.09 on one close of a stock, and no mean over days changes by more than 0.0002. With the library's new default (a prior of 30 and at most 30 steps), the error of a day changes by at most 0.12 on SPX and the coins and by at most 0.27 on a stock, and the means by at most 0.014. With CVI, 11 fits of stocks have a pair of smiles above the bound of 24, and the library now refuses eight of them. The published numbers stay those of the tag `paper-evidence-2026-12-25-final`.
- **Another program.** A prototype written before this one, with its own code for the rules, gave the errors of seven rules on the development days of SPX, for the full chain, the monthly one and `thin-0.4`. They agree to within 0.003.
