# Second review of PR #14, "Interpolating Volatility Smiles between Expiries without Arbitrage"

Reviewed at commit ae333d5, December 26, 2026, by Claude for Thibault Vatter, again as a
referee, a trader and a staff engineer. The first review is [REVIEW.md](REVIEW.md).
Line comments are on the pull request. Text to paste is in
[snippets-2.tex](snippets-2.tex), and the scripts behind my numbers are in
[checks-2/](checks-2).

## 1. Verdict

**This is now a paper with one question, a sharp theorem and an honest test.** It is
much better than the version of yesterday. The question comes first, the competitors
are there, the failed claims are in the text, and the theorem on rules at equal strike
has become a real result. My 35 comments were answered one by one, and where the
answer disagrees with me, the answer is right.

**I found no error in the mathematics,** including the parts that are new.

**It is not ready to send.** In order of importance:

1. The rows for the chain that the introduction is about are empty. I filled them for
   one half-year of SPX, and they change the message for the better (3.1).
2. As stated, the main theorem does not apply to SVI smiles, although the introduction
   says that such smiles will do. The proof covers them (3.2).
3. Table 3 makes the reader ask why V and not log V. The paper has most of the answer
   and does not give it (3.3).
4. White's rule is missing from the theorem on failures (3.4), and the paper does not name
   the simplest repair: test, and fall back on averages along rays (3.5).
5. The new text on White's failures leaves out SPX in 2025 and the single stocks, which
   are the strongest cases (3.6).
6. SIAM's policy on AI has two requirements that the paper does not meet yet (3.7).
7. 58 of the 136 numbers in the text are provisional, and all market results will be run
   again. Stop polishing Section 5 until then.

**Venue:** *SIAM Journal on Financial Mathematics* fits this version. The theorems lead,
and the article has 29 pages.

## 2. What I checked

| Claim | Check | Result |
|---|---|---|
| Theorem 2.3, Corollary 2.4, Proposition A.1, Theorems 3.1, C.1 and C.2 | Read again; the identities were already redone in sympy for the first review | No error |
| Theorem 3.2 (equal strike and equal delta), new form | Proof line by line, second derivatives by hand | No error |
| Theorem 3.3 (any rule at equal strike), new form | All four steps by hand | No error, no gap |
| Lemma A.2 (events), new | By hand, and 400 random laws from the definition (`events.py`) | Holds, also with a default |
| Averages of log V on straight wings (line 596) | By hand | Correct |
| Appendix D, factors of the skew | By hand | Correct |
| `make paper-checks` | Run | Passes, 36 seconds |
| `make paper` | Typeset with other fonts | No undefined reference, 29 and 19 pages |
| 54 tests, 7 failures, 4 claims | Counted in the tables | Correct |
| Percentages of Sections 5.2 to 5.4 against Tables 2, 3 and 5 | Recomputed | Agree |
| Table SM9, bitcoin, July to December 2025 | Full rerun with the present code | Identical |
| Table SM9, SPX, July to December 2025 | Full rerun | Identical |
| White's rule on SPX and bitcoin, July to December 2025, in the new tables of the protocol (#15) | Full rerun | Identical |
| White's rule | Compared with [White's text](https://quant.opengamma.io/Local-Volatility-OpenGamma.pdf) | The coordinate k/√T and the variables are his. His spline takes four expiries, the paper's version two, as stated |

Not checked, because I do not have the quotes: SPX in 2023, 2024 and 2026, the
Nasdaq-100, the Russell 2000, ether, bitcoin before 2025, and the single stocks.

## 3. Main findings

### 3.1 The most important rows are empty, and they are good news

The paper opens with the fact that most underlyings have four monthly expiries. Tables
2, 3 and 4 have a row for this chain, the cycle, and nothing in it. I ran it with the
code of `paper/evidence`, on SPX from June 30 to December 31, 2025 (126 days, the mean
of the three cycles, first fit, power of time, beyond two weeks):

| Rule | Guarantee | Error | Rays against it | January cycle | February | March |
|---|---|---|---|---|---|---|
| **V along rays** | yes | **0.229** | | 0.219 | 0.230 | 0.238 |
| V at equal d₂ | no | 0.231 | −1% [−3, +2] | | | |
| V at equal d₁ | no | 0.236 | −3% [−6, −1] | | | |
| shape | no | 0.240 | −5% [−13, +3] | | | |
| log V along rays | no | 0.242 | −5% [−14, +2] | 0.222 | 0.257 | 0.248 |
| White | no | 0.243 | −6% [−15, +3] | 0.222 | 0.258 | 0.249 |
| V² along rays | yes | 0.269 | −15% [−19, −9] | 0.269 | 0.266 | 0.271 |
| normal volatility along rays | yes | 0.306 | −25% [−32, −19] | 0.279 | 0.320 | 0.319 |
| equal probability | yes | 0.312 | −26% [−34, −20] | 0.285 | 0.325 | 0.326 |
| usual rule | no | 0.509 | −55% [−62, −48] | 0.444 | 0.498 | 0.584 |
| equal strike | no | 0.607 | −62% [−69, −55] | 0.585 | 0.623 | 0.611 |

- The rule of the paper is the closest of all, with or without a guarantee. The first
  five competitors are ties or nearly so. **On this chain the guarantee costs nothing.**
- The exception of the monthly chain, where normal volatility and equal probability win,
  does not appear here.
- White's rule has arbitrage on 11% of the days, averages of the shape on 17%, equal d₁
  and equal d₂ on 2%, and the others on none.
- The largest V² − kVV' over 1,134 pairs is 0.45.
- Within two weeks it is the other way round. White's rule and log V along rays have
  errors of 0.60 against 0.77 for V along rays. Few days have such quotes on this chain
  (47).

This is one half-year of one index, on which the fits had been evaluated before, and I
did not run the last three rules of Table 2. So it is a reason to run the chain first,
not a result to print. If it holds in 2026, put the cycle at the top of the
abstract and of Section 5.

### 3.2 The theorem as stated leaves out SVI

Theorem 2.3 asks that on almost every ray both smiles satisfy V² − kVV' ≤ 24, or both lie
on straight wings. A raw SVI smile has neither far from the money. Its total variance is
a branch of a hyperbola, and V² − kVV' grows like α + β|k|/2 if the wing rises. So the
theorem never applies to a pair of SVI smiles with a rising wing, while the
introduction (line 157) gives the SVI family as an example of smiles that one can use.

The proof is better than the statement. It uses only (A.5), and the remark at line 1151
says that SVI satisfies it far enough out. Put (A.5) into the theorem. Item 1 of the
snippets has the text. The rational test of Section SM10 stays as it is.

### 3.3 Why V and not log V?

In Table 3 averages of log V along rays are closer than those of V on 11 of 12 sparse
chains, by up to 11%. They fail for 2 of 111,829 pairs and, in Table 4, on fewer than 1% of
the days of ether and on no day of the other samples that have them. A trader will ask why the paper does not recommend them. The text has pieces of the
answer in three places (lines 391, 593 and 886).

**A cleaner way to say it.** With the level (4.1), log V along rays is
v_t(y) = v₀(y)^(1−s) v₁(y)^s with the same s on every ray. White's rule is this
formula at equal k/√T. So the way from White's rule to the rule of the paper has two
steps:

| Step | What it brings on SPX in 2026 | Increase of the error, sparse chains of SPX, both periods |
|---|---|---|
| From k/√T to k/V | Days with arbitrage, all expiries: from 71% to none | 2% to 6% |
| From log V to V | The theorem | 4% to 13% |

**Is there a theorem for log V?** I looked for one. On a ray let h = 1 − kV'/V. Averages
of log V are free of butterfly arbitrage if on almost every ray both smiles satisfy

- (C) V² ≤ 8h/(h² − 2h + 3) where h ≥ 1, and V² ≤ 4 exp(1 − 1/h) where h ≤ 1,

or both rise with (V²)'' ≥ 0 and, for every weight,

- (W) v²t²/4 + max(t₀², t₁²) ≤ 1, where tᵢ = vᵢ'/vᵢ, and t and v belong to the average.

*Proof of (C).* With X = log v, t = X' and j = 1 + yt = 1/h, the density factor divided by
v is X'' + E with E = (1 + yt)(1 − v²t²/4) − t². The determinant of the second derivative
of E is v²t²(2j − v²(3j² − 2j + 1)/4), so E is concave where v² ≤ 8j/(3j² − 2j + 1). The
logarithm of the right side is concave in j up to j = 1 and convex after it. Replacing it
by its tangent beyond j = 1 gives (C), and the points with (C) form a convex set.
*Proof of (W).* If (V²)'' ≥ 0, then X'' ≥ −yt³, and the two brackets that are left are
nonnegative under (W).

At the money (C) is V² ≤ 4 in place of 24. In a sample of market pairs it is often too
strong (`logrule.py`; `logcheck.py` tests the condition on random points):

| Chain | SPX, July to December 2025, every 10th day | Bitcoin, same months, every 8th day |
|---|---|---|
| all expiries | 622 of 699 | 181 of 195 |
| full, every third hidden | 408 of 470 | 120 of 139 |
| monthly | 143 of 202 | |
| cycle | 103 of 117 | |
| factor 2.2 | 61 of 81 | 76 of 86 |
| factor 5 | 26 of 39 | 42 of 46 |

These are the pairs on which every ray has (C) or (W), 67% to 93% of them.

So one condition per smile settles every pair for V, and it does not for log V. **That is
a reason for V that the paper can give in one sentence.**

### 3.4 White's rule belongs in Theorem 3.2

Theorem 3.2 covers equal strike, equal k/V(0) and equal delta. The rule whose failures the
paper counts is not in it. It fails next to flat smiles as well, and more easily: at every
strike, the money included. For two smiles with the same implied volatility c and the
slopes ±δ at one x = k/√T, both with density zero there, the average with equal weights has
g = −δ²(x²/c² + 1 − (T₀ + T₁)c²/8). `white.py` proves the formula and builds the two smiles.
Item 2 of the snippets has the text.

### 3.5 Test and fall back

The strongest objection to the paper: take the most accurate rule, test it, and use another
one where it fails. That has a guarantee too. The paper says that a user of White's rule
has "to repair" the surfaces that fail (line 892). He does not. He can take averages along
rays for the pairs that fail, and by Theorem 2.3 these always work. The paragraph on repairing
in the introduction (line 97) does not name this either.

I scored this on SPX, July to December 2025, with White's rule where a pair has no
arbitrage at any weight and rays elsewhere:

| Chain | V along rays | White | White, with rays where it fails | Days with such a pair |
|---|---|---|---|---|
| full | 0.015 | 0.015 | 0.015 | 57% |
| monthly | 0.205 | 0.189 | 0.189 | 51% |
| cycle | **0.229** | 0.243 | 0.244 | 11% |
| factor 2.2 | 0.297 | 0.268 | 0.269 | 16% |
| factor 5 | 1.204 | 1.130 | 1.120 | 10% |

So for accuracy alone the combination is 7% to 9% better than rays on the monthly and the two
sparse chains, and not on the cycle. On bitcoin White's rule
failed for only 5 of 2,170 pairs, and the combination is between 1% better and 3% worse than
rays. Say so, and claim it: the theorem is what makes the fallback safe. Its own price is that
the rule for a pair can change from one day to the next, so prices move without the market.

### 3.6 The strongest failures of White's rule are not in the paper

The last commit counts the days with arbitrage in every sample of Table 1. That is right. The
introduction now says 71% on SPX in 2026, "the worst one", and 9% to 30% on the other index
samples. This makes 2026 look like an exception, and it is not. The new tables of the protocol
in #15 also have SPX in 2025, between all expiries: **56% of the days in the first half and 60%
in the second.** The first half served to choose the level (4.1), but that does not matter for
this count. So say "on 56% to 71% of the days of SPX since 2025, and on 30% before".

The same tables have the single stocks, and the article does not mention them in this context:

| Data, LSCW, all chains and clocks | Pairs | Total variance decreases in time | Between quoted strikes |
|---|---|---|---|
| indexes, bitcoin and ether | 219,220 | 4,884 (2.2%) | 727 (0.33%) |
| single stocks | 8,617 | 388 (4.5%) | **267 (3.1%)** |

On stocks White's rule fails between quoted strikes nine times as often, and there most
failures are between quotes, not beyond them. This answers the trader who says that failures in
the wings do not concern him. Give these numbers in Section 5.5. I do not
know the reason, and I do not have the quotes. Look at a few of these pairs before you print
the number.

### 3.7 SIAM's policy on AI

SIAM's [policy](https://epubs.siam.org/artificial-intelligence) (version 2.1, December
2026) has two points that concern this paper directly:

- Every submission needs a "Disclosure on AI Use". The paper has none, and the public
  history of this repository shows how much was done with an AI. Write it now, while you
  remember who checked what.
- Authors must have read every work that they cite. The paper has 41 references. An earlier
  description of this pull request said that Andreasen and Huge and Conze and
  Henry-Labordère were cited through other texts only. That sentence is gone from the
  description, and so is the list of what was unread. Go through all of them yourself, and
  keep the list until it is empty.

### 3.8 Smaller points

- **Lucic's talk.** The first review asked for a letter to him. Neither the paper nor the
  description of the pull request mentions the talk now. The link between calendar and
  strike arbitrage at fixed delta is already announced in the abstract of his paper of
  2022, which you cite, so the talk may be less of a threat than I thought. It still has to
  be cleared.
- **The start of the clock.** The answer to the first review says that the paper mentions
  it. The sentence was lost in the last rewriting. Item 5 of the snippets.
- **Default.** Lemma A.2 also holds if the factor can be zero. Add the clause.

## 4. Section by section

| Section | Role | Verdict |
|---|---|---|
| Title | | Better than the first one. It says what the reader gets |
| Abstract | 195 words, within SIAM's limit of 250 | One sentence is hard to read and the last one has no number (comment at line 31) |
| 1 Introduction | Problem, dilemma, rule, theorem, findings | Strong. The third paragraph has 19 lines and 12 citations: split it at "Other rules". Cut the last sentence of the paragraph on Section 3 |
| 2.1, 2.2 | Rays, density, main theorem | Very good. The proof in the body is the right half. Fix 3.2 |
| 2.3 The condition | What 24 means | Good. The tangent picture and the 490% are what was missing before |
| 2.4 All dates | What a user builds | Good |
| 3.1 The constant | Sharpness | Good, with the idea in words |
| 3.2 Equal strike and delta | Why rays | Good. Add White's rule |
| 3.3 Any rule at equal strike | The most surprising result | Excellent. The last paragraph is about log V along rays and belongs in 5.3 |
| 4 The skew | Bridge to the data | Good. Move the derivation of the chord's error to Appendix D |
| 5.1 Design | | Clear and complete. The paragraph on claims is a model |
| 5.2 Rules with a guarantee | First finding | Right question. Needs the cycle |
| 5.3 The cost | Second finding | Right question. Reorganize as in 3.3, and add 3.5 |
| 5.4 The gain and where | Third finding | Good. "Its two sources" is the clearest paragraph of the section |
| 5.5 Single stocks | Limits | Honest. Add White's failures (3.6). The third paragraph has 16 numbers: use Table SM17 |
| 6 Discussion | When to use it | Good. The first two paragraphs are what a desk will read |
| Appendices A to D | Proofs | Correct and complete |
| Supplement | All claims, all data | Good. The question at the head of each section works well |

## 5. The trader's reading

- **Would I switch?** With four monthly expiries, yes, if 3.1 holds in other periods. With a
  full index chain, no reason to.
- **Which volatility at the money?** Table SM17 answers a question that the text does not ask:
  what is the safe default if I do not know whether an event is near? Rays with the *linear*
  level of the usual rule are closer than the usual rule in all four cases, before
  announcements and on ordinary days. The power of time is better on quiet days and has four
  times the error before an event. Put this as advice into Section 6.
- **Within two weeks** I would not use the rule on SPX. The paper says so.
- **What I still miss** is a chain that is sparse by itself. The cycle is copied from a dense
  chain, whose quotes may be tighter than those of a name with few expiries. The monthly
  chain of single stocks, which the protocol already defines, is the closest thing to it.

## 6. The engineer's reading

The state of the code is good: one set of tools for the checks, sympy in place of a homemade
algebra, a CI job that proves and typesets, rows that are written by a program. What is left:

1. **The numbers cannot be made on this branch.** `make_numbers.py` and `check_typed.py` need
   #15. Neither is in the Makefile or in CI, and nothing ties `numbers.tex` to `tables/`. After
   #15 is merged, add `make paper-numbers` and write one commit and one hash of the results into
   the header of both.
2. **Provisional code.** `make_numbers.py` has 1,109 lines, and a good part handles sources that
   disappear with the final run: folders that are missing, a sample of days, a scaled column.
   Delete these branches then. 89 of its 225 macros are used nowhere.
3. **AGENTS.md** still says that generated results stay out of git, while this pull request adds
   `numbers.tex` and 86 files of table rows. Tracking them is right. Change the rule.
4. **Order of merging.** #13, #15, this one, as the description says. All three are drafts or
   open, and #13 will change every number here.

## 7. Order of work

1. Merge #13 and #15, and run everything once, with the cycle and White's rule on all data.
2. Change Theorem 2.3 (3.2) and add White's rule to Section 3.2 (3.4). Neither needs data.
3. Rewrite 5.2 and 5.3 around the cycle and the two steps (3.1, 3.3, 3.5, 3.6).
4. Read every reference, write the disclosure, write to Lucic.
5. Abstract last.
