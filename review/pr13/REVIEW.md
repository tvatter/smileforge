# Review of PR #13 and of the note

Reviewed at commit 5873176, December 24, 2026, by Claude for Thibault Vatter.
Three readings: a referee, a trader and a staff engineer. Line comments are on
the pull request. New theory and rewritten text are in
[proposal.tex](proposal.tex). Scripts and prototypes are next to this file.

*Revised the same day, after Thibault's reply on #12. Changed: 3.1, the venue
(7), the order of work (8), and what follows from them. The first version asked
to reopen #12 as the library's main interpolation. It passed over the variants
that #12 had already measured, and undervalued a guarantee that needs no proof
between the slices.*

## 1. Verdict

**The mathematics is right, the code is good, and the generalization to CVI is
the correct move.** I found no error in the lemmas and propositions, no
uncertified surface through the built-in families, and I reproduce the tables
on the snapshots supplied.

**The note sells the wrong things.** It leads with inserted slices and LSCW.
The checks below point elsewhere:

1. The factor of five from inserted slices is measured against the plain blend
   of calls, whose inflated wings are well known. Total variance linear in time
   gets nearly all of it with no inserted slice. The note has to show that
   baseline, whichever rule the library uses (3.1).
2. LSCW's lead over CVI is its coupling across expiries, not its slice. CVI
   with the same term matches or beats it on BTC (3.2).
3. The cost of the certificate comes from running every sign test in Python
   integers. A floating-point filter removes most of it (3.3).
4. The strongest argument for the method is missing: CVI as fitted leaves
   undefined local volatilities inside the quoted strikes on 12 of 14 SPX days,
   and the repair removes them all (3.4).

**Venue: the academic paper first, then *Risk*.** The theory of 3.1 now has a
result of its own, and a preprint gives the short article a place to send its
proofs. The *Risk* article is about CVI, its repair and local volatility, at
half the length of the note (section 7).

**The pull request.** One soundness bug to fix before merging: the proof cache
trusts a family's `__eq__` (5.1). The rest can follow in separate requests.

## 2. What I checked

| Claim | Check | Result |
|---|---|---|
| Lemmas 1–6, Propositions 1–2 | Rederived, identities checked symbolically | Correct |
| Certified surfaces are free of arbitrage | 6,000 random points on SPX and BTC surfaces, exact rationals | No violation |
| Snapshots | SHA-256 against `manifest.csv` | 310 of 310 |
| Tests | Locked environment, Python 3.12 | 215 pass |
| Table 2, synthetic and BTC | Full rerun: 60 markets, 184 days | Reproduced |
| Table 2, SPX | Every ninth day, 14 days | Same pattern, not the full table |
| Table 3 | One 2.1 GHz Xeon core | Totals within 10% |
| Fit stopped after six steps | Compared with converged fits | Cap hit on 40% of BTC and all SPX fits, under 0.01 bp of IV |
| Audit | Full synthetic and BTC | Reproduced |

The one difference: 590 gaps of CVI certify as built on synthetic data, not 591
of 780. The ablations of section 3 use the test days. They explain the results
and should not be used to choose settings.

## 3. Four findings that change the note

### 3.1 Linear total variance: a baseline for the note, a theorem for the paper

**Keeping #12 out of the library was right.** The blend is free of arbitrage by
construction, so only slices need a certificate. The certificate of #12 costs
more than the inserted slices that it would replace.

Same fits, quotes and machine for every row. LSCW, errors at held-out expiries
in half-spreads (92 BTC days, 14 SPX days), and milliseconds added to the fit,
repair and certificate of the fitted slices, which take 8 on BTC and 119 on SPX
(medians of 8 and 6 surfaces):

| Between the fitted slices | Error, BTC | Error, SPX | Time, BTC | Time, SPX |
|---|---:|---:|---:|---:|
| Blend, no slice | 4.288 | 0.364 | 0 | 0 |
| **Blend, four slices (the note)** | **0.851** | **0.328** | **18** | **161** |
| Linear, no slice, exact proof of #12 | 0.914 | 0.327 | 58 | 457 |
| Linear, one slice, exact proof | 0.808 | 0.329 | 120 | 948 |
| Linear, four slices, exact proof | 0.805 | 0.327 | 308 | 2,240 |
| Linear, no slice, filter, wings exact | 0.914 | 0.327 | 8 | 45 |

This agrees with #12 and fills in what it did not have, the 2025 SPX chains:

- **With no slice, linear total variance ties the note's method on SPX** and is
  7% worse on BTC, as on your synthetic markets (152.9 against 144.3).
- **The gain of the variant that costs 11 times more takes one slice, not
  four**: 0.808 against 0.805 on BTC. Against the note's method, one slice gains
  0.043 [0.034, 0.053] there. On SPX it gains nothing, and is clearly worse on 2 of 14 days.
- **Your guess on speed holds for the exact proof.** The
  [filter](prototypes/gap_filter.py) reverses it: it proves 100% of the cells on
  BTC and 99.95% on SPX. It would speed up the note's own checks as well, so
  speed will not decide between the two rules once it exists. Its error bound
  is argued, not proven.

**What the note needs, whichever rule it uses.** A referee who knows what the
blend does to the wings will not accept it as the baseline. Add the row "linear,
no slice" to the table. The factor of five becomes 7% on BTC and nothing on SPX,
so the case for the inserted slices is the guarantee without a proof in time.
That case is good. Make it in those words.

**What inserted slices do not fix.** Within a gap, local volatility keeps a
saw-tooth at each of them:

![Local volatility inside one BTC gap, by interpolation](figures/local-vol-gap.png)

**What the academic paper gets.** "Every gap needs its own proof" has a better
answer than a certificate. The identity of the proposal gives a condition on the
two slices alone, with no test in time (Proposition 2). With h = 1 − kw'/(2w):

    β = (w₁ − w₀)/w₀ · (h₀² − h₁²)⁺ + k² (w₀'w₁ − w₁'w₀)² / (4 w₀³ w₁)

If β ≤ (√g₀ + √g₁)² at every strike, no smile in between has butterfly
arbitrage. β is of second order in the difference between the slices, which
explains why no real gap fails: a failure needs slices far apart or a density
close to zero. On a dense grid of strikes, the condition holds for:

| | Gaps | Condition holds |
|---|---:|---:|
| BTC, LSCW | 396 | 396 |
| BTC, CVI | 396 | 392 |
| SPX, LSCW | 755 | 755 |
| SPX, CVI | 755 | 754 |

The exact certificate proves the other five. So the paper has a question that
every desk meets, a clean answer, and evidence that the answer is nearly always
yes. I found no earlier version of the identity or of the condition. I did not
search exhaustively, so check before claiming them.

**Recommendation.** Keep the blend and the inserted slices in the library and in
the *Risk* article. Keep #12 closed, and port `certify_gaps` to families as code
for the academic paper. Look again at one slice with the linear rule once the
filter exists.

### 3.2 LSCW's lead is its coupling

CVI imposes f'' = 0 at both end knots. Its slice is therefore a natural cubic
spline through its knot values: LSCW and CVI have the same function space on
the same strikes. The largest difference on fitted slices is 4e-11.

| Distance outside the spread | BTC strikes | BTC wings | SPX strikes | SPX wings |
|---|---:|---:|---:|---:|
| LSCW | 0.108 | 0.266 | 0.0008 | 0.259 |
| LSCW without the coupling | 0.319 | 0.599 | 0.0012 | 0.626 |
| LSCW with squared loss | 0.108 | 0.266 | 0.0008 | 0.259 |
| CVI | 0.160 | 0.370 | 0.0015 | 0.536 |
| CVI with the coupling | 0.108 | 0.233 | 0.0013 | 0.358 |
| CVI with the coupling, LSCW's knots | 0.103 | 0.232 | 0.0021 | 0.288 |

184 BTC days, 14 SPX days, slices repaired, coupling scale 0.35 untuned.

- On BTC, CVI with the coupling ties LSCW on strikes and beats it in the wings
  by 0.033, 95% interval [0.011, 0.059].
- On SPX wings, LSCW keeps 0.099 [0.018, 0.190] with CVI's knots, and
  0.029 [−0.028, 0.091] with its own.
- The Huber loss changes nothing at this precision. "Robust" is not a selling
  point on these data.

Your branch `exp/why-lscw` takes ingredients away from LSCW. This is the
missing arm: the coupling added to CVI. It weakens "LSCW is the better slice"
and gives something better: **one convex term improves CVI's wings by about a
third**. A CVI user can add it to the quadratic program tomorrow.

### 3.3 The slice tests can be 20 to 35 times cheaper

The [prototype filter](prototypes/float_filter.py) evaluates the same Bernstein
coefficients in floating point, with an error bound, and leaves the undecided
cells to the exact code.

| One surface with four inserted slices per gap | Cells proven | Filter | Exact |
|---|---:|---:|---:|
| BTC, LSCW | 100% | 0.9 ms | 19 ms |
| BTC, CVI | 100% | 1.2 ms | 37 ms |
| SPX, LSCW | 99.9% | 4.8 ms | 135 ms |
| SPX, CVI | 99.8% | 5.9 ms | 207 ms |

The exact column includes the wings, which the filter leaves alone. With the
calendar tests filtered too, which I did not write, a certified LSCW surface on
SPX would take about 90 to 100 ms instead of 339. That is an estimate from the
parts, not a measurement. The bound allows 256 rounding units and I observed at
most 2.3, but it needs a written error analysis and an underflow check before
it decides anything.

This touches a rule in AGENTS.md, that no floating point enters a decision in
`exact.py`. Put the filter in its own module and run the full exact path in CI.

### 3.4 The practical case is missing

The introduction says that CVI's violations are "too small to trade", which is
an argument against reading on. Trading them is not the point. Dupire's formula
divides by the density and takes the root of a calendar derivative.

On 14 SPX days, halfway between consecutive expiries, at 101 strikes inside the
range that both quote, with total variance linear in time:

| | Days with an undefined local volatility | Nodes |
|---|---:|---:|
| CVI as fitted | 12 | 197 of 76,255: 170 calendar, 30 density |
| LSCW as fitted | 11 | 219 |
| Either, repaired | 0 | 0 |

Some nodes fail both conditions. BTC has none over 23 days, so this is a
finding about dense SPX chains. Extended to all 126 days, it is the exhibit
for *Risk*.

## 4. The two readers

### 4.1 Academic referee

*Major points*

1. **The main theorem is an assembly.** Q = 16f²g is a substitution, the wing
   is a quadratic, and the blend is Gatheral and Jacquier's lemma. Useful, but
   thin for an academic journal. Linear total variance supplies results that
   are not: the identity, the condition on two slices, and the finite test of
   #12 (Propositions 1 to 3 of the proposal).
2. **"Sound but not complete" undersells the certificate.** It is complete for
   surfaces with a margin, with an explicit depth (Theorem 1 of the proposal).
   With nine halvings it accepts every cell whose minimum of Q exceeds
   5.3e-8 times the largest coefficient of Q''.
3. **The shared-shape lemma is the best idea in the note and is buried** in the
   LSCW section. It holds for any family and explains why the coupling keeps
   the repair small. Move it to the section on surfaces and prove the
   quantitative version: how far may shapes drift, given the growth of a?
4. **The repair is a step of sequential quadratic programming for LSCW only.**
   The note says so in passing ("if the fit is unconstrained"). CVI's optimum
   sits on its constraints, so the gradient there is not zero, and CVI is now
   the main application. Add the term gᵀν to the program, or call it a
   projection and stop there. Your trial of CVI with the Bernstein rows inside
   its program gives the same accuracy, so the second is enough for *Risk*.
5. **Flexibility has no theorem.** A density result would supply one: certified
   splines approximate any arbitrage-free surface. The proposal has the
   outline, with one step still to write.
6. **Priority on the wing condition.** Proposition 7.1 of Deschâtres's *The
   maximum-skew constraint* (May 2026) already proves the equivalence that the
   note states after Lemma 2. My review of the previous version offered a proof
   without knowing of it. Cite it.

*Related work to add*: SANOS (Buehler et al., arXiv:2601.11209), which has
smooth arbitrage-free price surfaces at all strikes and times and so narrows
the novelty claim; Glasserman and Pirjol on W-shaped smiles; your own *Deep
smoothing* (NeurIPS 2020); eSSVI and its calibration.

*Evidence*: one crypto asset and one index. The introduction promises earnings
shapes, and the only one is synthetic. Either add a few single names around
earnings or drop the promise.

### 4.2 Trader

- **What I would use**: the repair and the certificate on the CVI fit I already
  have. The note should say so in its first paragraph.
- **What I would ask first**: do my marks move? They should not where the
  surface already certifies, and today they do (5.2).
- **Milliseconds**: the introduction asks for them, and an SPX surface takes
  339. Fix the certificate or change the sentence.
- **Stability**: nothing on successive refits. In a small jitter test
  (three days per market, 12 refits) the coupling lowers the standard deviation
  of CVI's refitted volatilities at every moneyness, typically by a fifth. That
  is worth a proper exhibit, and it matters more to a desk than strike blocks.
- **Clock**: overnight, weekend and event variance need business time. Any
  increasing weight keeps the blend free of arbitrage, so say that θ(t) may run
  on any clock.
- **Speed table**: "7 times faster" compares an unconstrained fit with a
  constrained one. LSCW's fit with its repair against CVI's fit is the fair
  pair: 3.7 against 17 ms on BTC, 81 against 100 on SPX.
- **After the last expiry**: say what a user should do, even in one sentence.

## 5. Code

### 5.1 Correctness

- **The proof cache can certify a false surface.** `_slice`, `_pair` and
  `_exact` are keyed on the family object. A family whose `__eq__` compares
  only its knots inherits the proofs of another one: `checks/cache_key.py`
  gets `certify(...) == True` for a slice that violates the butterfly
  condition. `Natural` and `Clamped` are safe. The `Family` protocol is public,
  so fix it: key on the exact coefficient table. `clear_cache()` also leaves
  `_exact` filled.
- **`exact()` and `at()` can disagree, and only a docstring says not to.** Let
  a family provide `exact()` alone, and build one float evaluator from it. I
  tried it: identical for `Natural`, within 9e-16 for `Clamped`, and 1.5
  against 1.1 ms for 5,000 points. It removes the caveat and half of the
  protocol.
- `Surface.iv` accepts one maturity per call. A list raises an unhelpful
  `TypeError`. Vectorize it or say so.

### 5.2 Design

- **Certify before repairing.** 87% of the synthetic and 93% of the BTC
  surfaces of CVI that already certify are still moved, because the repair's
  float rows are stricter than the certificate. `insert` already certifies
  first, and explains why at lines 236–239. Do the same in `_build`.
- **`exact.py` contains the natural spline** (grid checks, parameter names,
  basis coefficients), and imports the family module back. Move that to
  `natural.py`, next to `bspline.py`. `exact.py` then knows no family.
- **Functions shadow modules** (`fit`, `repair`, `insert`), which costs a rule
  in AGENTS.md. Rename the modules: `lscw.py`, `_repair.py`, `_insert.py`. With
  that, `fit.py` no longer has to import CVI to dispatch on a string.
- **`trace` is an untyped dictionary** with about 20 keys, written by four
  modules and read by the benchmark. Make it a dataclass. `_lap` and `_count`
  are utilities and do not belong in `insert.py`.
- **Four candidates per failing gap** are a lot of machinery. Report how often
  each of the last three is the one that passes, and drop those that never are.
- **`Draft` borrows unbound methods from `Surface`.** Split evaluation from the
  proof: an evaluator that anyone may build, and a `Surface` that holds one
  after certification.
- `_Program.__init__` is about 85 lines. Split it into objective, scaling and
  constraints, and add the optional coupling there.
- In the benchmark, the `CVI` arm solves the program that `CVI+ops` solves
  again. Use the stage. The labels `smileforge`, `LSCW-fit` and `CVI+ops` do
  not match the note.

### 5.3 Performance

- The filter of 3.3 comes first, as the exact checks take 52 to 87% of the
  total.
- `_cuts` builds dense rows of the size of the whole surface, while each row
  touches one or two slices. Keeping the blocks makes the Gram matrix banded.
- When the inserted slices certify, the pairs of fitted slices proved before
  follow from them. Skipping them saves about 7% of the certificate.

### 5.4 Tests and numbers

The tests are good, in particular the comparison with rational arithmetic. Two
additions: the cache case above, and a check that a repaired surface which
already certified is unchanged. Generate the note's numbers as LaTeX macros
from the report files. The comments that say which column each number comes from
are careful, and still leave the copying to a person.

## 6. The note, section by section

| Part | Role now | Suggestion |
|---|---|---|
| Title | "Insert, Repair, Certify" | Not the order of section 4, nor the order run. "Certified volatility surfaces from cubic splines" |
| Abstract | Contents list | Problem, result, one number |
| Intro 1 | Four demands of a desk | Good. Drop the demands that the evidence does not meet |
| Intro 2 | Existing methods | Say what breaks downstream, not that violations are too small to trade |
| Intro 3 (l. 121–144) | Definition, theorem, three operations, disclaimer | Split in three. "Not the headline" contradicts contribution 1 |
| Intro 4 | Generality, then LSCW | LSCW gets one sentence |
| Intro 5 (l. 165–179) | About twelve numbers | Keep three |
| Related work | Good on price space | Add the papers of 4.1. For *Risk*, one paragraph |
| Outline | Signposts | Delete for *Risk* |
| 2 Spline slices | Family, CVI, conditions, cells, wings | The Bernstein paragraph between Lemmas 1 and 2 belongs with the certificate. CVI's wing bound becomes a remark with its citation |
| 3 Surfaces | Blend, conditions, theorem | Say why the blend: it is free of arbitrage by construction. Cite the known inflation of the wings. Lemma 5 is one sentence of text. Lemma 6 moves here |
| 4 Repair, Insert, Certify | Method and settings together | One order throughout, the one that runs. Settings, scalings and the four candidates go to the repository |
| 5 LSCW | Half a paper | *Risk*: a box with the basis and the coupling. Academic: an example of a family |
| 5 "Surface" | Repeats section 4 | Delete |
| 6 Methods | Two models, much detail | Keep the choices that matter, cite the docstring for the rest |
| 6 Protocol | Clear | Move the history of the test sets (l. 1176–1183) to a footnote, and add SSVI and CVI with your rows, which the description of #13 says were scored too |
| 6 Operations | The factor of five | Add linear total variance as the baseline (3.1) |
| 6 LSCW | "The lead comes from the family and its fit" | Replace with the ablation of 3.2 |
| 6 Speed | Fit against fit | Compare like with like (4.2) |
| 6 Audit | Five ideas in one paragraph | One table: flagged, certificate, local volatility. Costs of arbitrage go to an appendix |
| Conclusion | Repeats the abstract | Scope and one open question. "A cheaper certificate" is no longer open |

## 7. Venue

You see an academic paper in the proposal. I agree, and I would now write it
first. The condition on two slices makes it a paper about one question, and the
*Risk* article can cite its preprint for the proofs. Split the material so that
neither repeats the other.

### Academic: when is total variance linear in time free of arbitrage?

| Part | Status |
|---|---|
| The two interpolations; what is known about the blend | From the note, with a reference for the wings |
| Identity, and the condition on two slices | Written |
| Sign tests for spline slices and for a gap | Written, in the note and in #12 |
| Certificate, complete up to a margin | Written |
| Slices of nearly one shape: the shared-shape lemma with a tolerance | To be proved |
| Density of certified spline surfaces | Outline, one step missing |
| Evidence: how close gaps come to failing, errors, local volatility, cost | Partly run |

*Quantitative Finance* and *Applied Mathematical Finance* fit it as it stands.
*SIAM Journal on Financial Mathematics* will want at least one of the two open
results. LSCW is an example here, not a contribution.

What could sink it: an earlier proof of the condition, so search for that first.
And the evidence has to include surfaces that are hard, such as single names
around earnings, where a density gets close to zero.

### *Risk*: CVI, repaired and proved

*Risk* asks for about 5,500 words at most. The source of the note has about
11,000 before the references.

| Section | Words |
|---|---:|
| 1. What sampled constraints leave behind (the local volatility exhibit) | 700 |
| 2. Sign tests for a slice | 900 |
| 3. Between expiries: the blend, and why it needs no proof | 600 |
| 4. Repair and certificate, with a box for the algorithm | 1,000 |
| 5. CVI on six months of SPX: errors, local volatility, time | 1,000 |
| 6. A term that couples expiries, with a box for LSCW | 500 |
| 7. Scope | 200 |
| **Total** | **4,900** |

The risk is a referee who asks why a desk should care, and 3.4 is the answer.
The author of CVI is a likely referee, so the tone of the comparison and the
citation of 4.1 matter.

## 8. Order of work

1. This pull request: the cache key, and certify before repairing.
2. The note: linear total variance as the baseline, and the coupling as the
   source of LSCW's lead.
3. A literature search on the condition of 3.1.
4. The academic paper: `certify_gaps` for any family, the condition as an exact
   test, harder data, the two open results.
5. The filter, then new timings.
6. Local volatility on all SPX days, stability over successive refits, and the
   coupling as an option of `fit_cvi`, with its scale chosen on development
   data.
7. The *Risk* article.

## 9. Files

| File | Content |
|---|---|
| `proposal.tex` | Propositions 1–4 and Theorem 1 with proofs, an outline of the density theorem, abstracts for both papers |
| `prototypes/linear_certificate.py` | Independent check of `certify_gaps`, for any family. About 2.4 times slower: port yours, not this |
| `prototypes/float_filter.py`, `gap_filter.py` | The filters of 3.3 and 3.1 |
| `checks/twoslice.py` | The condition on two slices |
| `checks/gapcost.py` | The times of 3.1. Needs a checkout of #12 |
| `prototypes/test_prototypes.py` | Tests, with the counterexample |
| `checks/interp.py`, `sfew.py` | 3.1 |
| `checks/linexact.py`, `linfloat.py` | Gaps proven, cost of the test in floating point |
| `checks/locvol.py`, `locvol_figure.py`, `blend_wing.py` | The blend in a wing |
| `checks/ablate.py`, `cvicoupled.py`, `samespace.py`, `stability.py` | 3.2 and the jitter test |
| `checks/lvgrid.py` | 3.4 |
| `checks/soundness.py`, `cache_key.py` | Section 2, the error of the filter, 5.1 |

Run them with `SMILEFORGE_DATA` set, for example
`uv run python review/pr13/checks/interp.py btc-test 1 lscw out.csv`. They are
review scripts, formatted and not linted. Delete `review/` before anything
here reaches `main`.
