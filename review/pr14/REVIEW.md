# Review of PR #14, "Averaging Volatility Smiles without Arbitrage"

Reviewed at commit c67a848, December 25, 2026, by Claude for Thibault Vatter.
Three readings: a referee, a trader and a staff engineer. Line comments are on the
pull request. Text ready to paste is in [snippets.tex](snippets.tex), and every
number below that is not in the paper comes from [checks/](checks).

## 1. Verdict

**This is the paper to write.** One idea, a proof that fits on a page, a sharp
constant, and a gain on real quotes. It is a better paper than the note and better
than my own draft for #13, which stayed with the usual rule and a test for each
gap. Here a condition on each listed smile is enough.

**The mathematics is right.** I read every proof line by line, redid the
identities in another algebra system and attacked the two theorems with 400 random
pairs of genuine laws each. I found no error.

**The numbers that I could check are right.** I reran bitcoin 2025. The full chain
agrees to the third decimal, and the sparse chains differ only because the clock
of the coins has changed since (6). I also ran the frozen rule on the half-year of
SPX that the paper leaves out, and the result holds there (3.10).

**The claims around them need work before anyone else reads it:**

1. The headline of 28% to 70% mixes two effects, and on the coins most of it is
   not the paper's idea (3.1).
2. The paper does not say how often the usual rule fails on market data. Its own
   pilot found no failure in three years, and I find none in 16,296 gaps (3.2).
3. Lucic's talk of September may overlap with the main theorem. It has to be read,
   or he has to be asked, before a preprint goes out (3.3).
4. The natural always-safe competitor, Andreasen and Huge, is neither cited nor
   compared (3.4).
5. The results section tells the story of three rounds. A reader wants the answer
   to four questions (4).

**Venue:** *Quantitative Finance* first, *SIAM Journal on Financial Mathematics*
second (section 7).

## 2. What I checked

| Claim | Check | Result |
|---|---|---|
| Lemmas, theorems, propositions, appendix | Read line by line, by hand | No error found |
| Density along rays and at equal delta, both sums of squares, (far), pair identity, determinant for every power | Again in sympy, from the definitions (`identities.py`) | Exact |
| Theorems 3.2 and 3.3 | 400 random ordered pairs of laws each, averages built point by point, arbitrage read from prices only (`laws.py`) | None fails |
| Same test on Table 1 | Equal d1, equal d2 and rays | Finds the arbitrage at both deltas, none on rays |
| The 11 scripts in `docs/paper/checks` | Run | All pass, in a few minutes |
| Rules code on `paper/evidence` | My own code for five rules, one gap (`rulecheck.py`) | Agrees to 4e-14 |
| Table 2, bitcoin 2025, full chain | Full rerun, 184 days | 1.363, 0.680, 0.580: identical |
| Table 4, bitcoin 2025, full chain | Same run, all rules | Identical |
| Intervals | Bitcoin and SPX 2025, blocks of four weeks in place of one | Slightly wider. Only the full SPX chain at the same level turns into a tie |
| Protocol | GitHub's push times against the stated download times | Each protocol was pushed before its data arrived, in rounds 2 and 3 only just before |

Not checked, because I do not have the quotes: SPX in 2023, 2024 and 2026, and the
coins before 2025. I did not run the CVI fits on SPX.

## 3. Main findings

### 3.1 The headline mixes the level and the coordinate

The usual rule has a level at the money that is linear in time. Averages along
rays are scored with the better level (8.1). So the 28% to 70% of the abstract is
the sum of two changes, and only one is the subject of the paper. Table 2 contains
the split:

| Change of the error on sparse chains | New level alone, equal strike | Rays instead of equal strike, same level | Both |
|---|---|---|---|
| SPX 2026, factor 2.2 | +13% | **−55%** | −49% |
| SPX 2026, factor 5 | +1% | **−64%** | −64% |
| Bitcoin 2025, factor 2.2 | −56% | −12% | −61% |
| Bitcoin 2025, factor 5 | −56% | −32% | −70% |
| Bitcoin 2022–24, factor 2.2 | −29% | −5% | −33% |
| Bitcoin 2022–24, factor 5 | −40% | −18% | −51% |
| Ether 2022–24, factor 2.2 | −25% | −4% | −28% |
| Ether 2022–24, factor 5 | −36% | −14% | −45% |

This is good news for the paper. On SPX in 2026 the coordinate does everything: at
the same level it gains 55% and 64%, and the new level alone gains nothing. On the
coins the coordinate comes second. A desk will ask for this split at once, because
it will compare with its own level at the money and not with a linear one.

Two more points on the same sentence:

- "With quotes that had no part in the choice of the rule" does not hold for
  bitcoin 2025. Section 9 says that these quotes had served to evaluate the fits
  and the first version of the rule, and Table 2 still lists them as "New data".
  They also give the 70%. Without them the range is 28% to 64%.
- The full SPX chain belongs in the abstract. There every rule except the plain
  average of call prices is within 0.02 half-spreads of the quotes.

The abstract in `snippets.tex` says all this at a shorter length.

### 3.2 The usual rule does not fail on market data, and the paper should say so

The first question of a referee or a trader is how often the usual rule gives a
negative density on real smiles. The paper says that it "rarely fails" (lines 884
and 1329) and that the coin quotes had been searched for such cases (line 1112).
It does not say what the search found. The protocol does: none, over 2022 to 2024.

I ran the same search on the two half-years that I have, with the LSCW smiles, 19
weights and a dense grid of strikes far into both wings (`usual_failures.py`):

| July to December 2025 | Neighboring pairs | Negative densities |
|---|---|---|
| SPX, all expiries and three thinned chains | 12,563 | 0 |
| Bitcoin, the same | 3,733 | 0 |

A referee who finds this in the protocol and not in the paper will wonder what
else is missing. Saying it costs nothing, and the argument becomes simpler:

- *Safety* is about guarantees. With the usual rule each gap has to be tested.
  Along rays a condition on each listed smile is enough, once, for every clock.
- *Accuracy* is the reason to switch, through the skew.
- *Events* are where safety could matter in practice. For them, see 3.5.

### 3.3 Novelty: one talk to clear

I found no earlier statement of the main theorems, and Sun's paper, the closest
one that I could read, does not interpolate between expiries. One item is open.
The abstract of Vladimir Lucic's talk at the [MathFinance
conference](https://www.mathfinance.com/events/26th-mathfinance-conference/) of
September 2026 says that its second part links calendar and strike arbitrage in
the coordinates of the normalizing transforms, and uses the link to build
surfaces. Those coordinates are d1 and d2, and the paper shows that averages at
equal d1 or d2 are not safe, so the results probably complement each other. But
k/V is minus their mean, and "probably" is not enough. **Write to him.** He is
also the most cited author in the paper and a likely referee.

The source comment at the top of the file (lines 1 to 19) lists what nobody has
read. arXiv publishes the source, so it has to go before the preprint does.

### 3.4 Missing competitor

[Andreasen and
Huge](https://www.risk.net/derivatives/2029822/volatility-interpolation) (*Risk*,
2011) build a surface without arbitrage in both expiry and strike, and many desks
and libraries start from their method. The source comment lists it as unread (line
16), and the text does not mention it. A referee will ask for it. At least it has
to be read and cited. Better, one more row in Table 4: between two expiries, one
implicit step whose length is a fraction of the gap, with the local volatility
calibrated to the next smile. It is always safe, like the last two rows, and it is
much closer to practice than averages of strikes at equal probability.

The mixture interpolation of van den Berg (arXiv:2606.12717) keeps the components
of both densities and moves their weights along a line. That is the average of
call prices in other words. One clause in the related work covers it.

### 3.5 Two events in a row break the usual rule, with genuine laws

Proposition 6.4 shows that the usual rule survives one independent event after a
flat smile. It leaves the reader with the impression that events are harmless.
They are not. The first smile has 2% of volatility and one event, a rise of 2%
with probability 94% or a fall of 31.3%. The second adds 1.5% of volatility and an
independent event, a rise of 12% with probability 40% or a fall of 8%. Both laws
are genuine and ordered. With equal weights (`two_events.py`, 30 digits):

| Average of | Least g, equal strike | Least g, rays |
|---|---|---|
| V² | −0.061 at K = 0.72 | 0.0004 |
| V | −0.100 at K = 0.72 | 0.0004 |

This is the example that the paper needs: a surprise in the first expiry, then a
second announcement, which is what a single stock looks like. It fits in Table 1
as a second pair, and it makes the case that market data does not make.

### 3.6 Say how weak the condition is

"V² − kVV' ≤ 24" means nothing to a reader. Here is the largest value for one
event, over five probabilities (`laws.py bound`):

| Volatility | Fall of 10% | 30% | 50% | 80% | 95% |
|---|---|---|---|---|---|
| 1% | 0.06 | 0.65 | 1.76 | 9.74 | **39.95** |
| 2% | 0.05 | 0.49 | 1.31 | 6.72 | **25.95** |
| 5% | 0.04 | 0.38 | 0.99 | 4.48 | 15.60 |
| 10% | 0.04 | 0.34 | 0.89 | 3.58 | 11.30 |
| 20% | 0.07 | 0.32 | 0.85 | 3.07 | 8.74 |

Only a possible loss of nearly everything breaks the bound. The condition of
Theorem 3.3 behaves in the same way. So the theorem is nearly unconditional, and
the exception has a name: a company close to default. Two sentences after Theorem
3.2 do it.

### 3.7 Why not normal volatility?

Theorem 3.1 has no condition at all and applies to any underlying. The obvious
question is why the paper then uses Black volatility, and it never answers. I
scored the rule on bitcoin (`normal_rule.py`), with the same level (8.1), beyond
two weeks:

| Bitcoin 2025, clock with slower weekends | Full | Factor 2.2 | Factor 5 |
|---|---|---|---|
| V² at equal strike | 0.662 | 0.711 | 1.713 |
| V along rays (Theorem 3.2) | 0.566 | 0.627 | 1.153 |
| V² along rays (Theorem 3.3) | 0.589 | 0.652 | 1.198 |
| Normal volatility along rays (Theorem 3.1) | 0.781 | 0.895 | 2.100 |

On SPX, July to December 2025, it is as good as V along rays on the full and the
monthly chains (0.015 and 0.199 against 0.015 and 0.205) and worse on the sparse
ones (0.459 and 1.970 against 0.297 and 1.204). So the unconditional rule is the
less accurate one where the choice matters. The likely reason is that a flat Black
smile is not flat in normal volatility, and its slope there changes with the
expiry. One row in Table 4 and one sentence close the question, and explain why
the harder theorem is worth proving.

### 3.8 Two sentences of the discussion are too strong

- "As simple as the usual rule" (line 1323). The usual rule is explicit at a
  strike. Along rays each strike needs one root, monotone and cheap, and so does
  every derivative through it. Say "nearly as simple".
- "If the smiles at the listed expiries are free of arbitrage, then so is the
  surface at all dates" (lines 1324 to 1326). The smiles also have to be ordered
  and to satisfy the condition. Fitted one by one, they need not be ordered.

### 3.9 The level depends on where the clock starts

A linear level does not change if the clock is shifted or rescaled. The level
(8.1) does not change if it is rescaled, but it does if it is shifted. Between
Friday expiries, slower weekends do both. So they leave the usual rule on the full
bitcoin chain at 1.363 and move the two others from 0.680 to 0.662 and from 0.580
to 0.566. It deserves a sentence next to (8.1), since the rule "has no parameter"
only once the clock is fixed.

A related point for a reader who builds local volatility: with (8.1) the variance
per unit of time at the money is p w/t, which jumps at every listed expiry unless
the exponents agree. The usual rule has the same defect. The introduction
criticizes averages of call prices for their saw-tooth, so section 4.2 should say
what this rule leaves.

### 3.10 The half-year that the paper leaves out agrees

Section 8 leaves out SPX from July to December 2025, because the fits had been
evaluated on it. The rule and the level (8.1) have not been scored there, as far
as the protocol says. I ran them as they are, LSCW only, beyond two weeks, over
126 days (`extra.py`, `reproduce.py`):

| Chain | Usual rule | V² at equal strike | V along rays | Rays against the usual rule | Rays against equal strike, same level |
|---|---|---|---|---|---|
| Full | 0.016 | 0.017 | 0.015 | −4% [−10, +3] | −14% [−25, −1] |
| Monthly | 0.283 | 0.286 | 0.205 | −28% [−38, −17] | −29% [−42, −15] |
| Factor 2.2 | 0.521 | 0.637 | 0.297 | −43% [−49, −37] | −53% [−57, −49] |
| Factor 5 | 2.553 | 2.992 | 1.204 | −53% [−57, −49] | −60% [−62, −57] |

The pattern of 2026 comes back, with the coordinate doing the work. All 14,526
neighboring pairs satisfy the condition of Theorem 3.2, with a largest V² − kVV'
of 2.2. Add these rows. A gap in the middle of the sample invites the question of
what was in it, and the answer is good.

## 4. Section by section

| Section | What it says | Role | Verdict |
|---|---|---|---|
| Title | Averages of smiles that stay free of arbitrage | | Keep. Short and searchable |
| Abstract | Idea, conditions, converses, evidence | Sells the paper | Rewrite the last two sentences (3.1) |
| 1 Introduction | Problem, idea, theorems, reason, converses, evidence | | Good. The convexity paragraph (162–170) is the best one of the paper |
| Related work | Coordinates, practice, safe rules, usual rule | Clears the ground | Add 3.4, halve Carr and Pelts |
| 2 Smiles along rays | Rays are a coordinate; order and density in it | Foundations | Good. Name 2.2 "Rays as a coordinate" |
| 3.1 Normal volatility | No condition; projective proof | Warm-up | Elegant. Answer 3.7, or it looks like the better rule |
| 3.2 Averages of V | Condition 24, with straight wings apart | Main theorem | State the usable case as a corollary, cut the pair identity |
| 3.3 Averages of V² | One condition | The cleanest theorem | Keep |
| 4 The whole surface | All dates, local volatility, finite test | What a user needs | Good. Move 4.3 into the appendix with one sentence left |
| 5 The conditions are sharp | 24 is the best constant | Closes the theory | Good |
| 6 Other coordinates | Deltas, probability, strike | Why rays | Strong but long. 6.2 can shrink to a remark |
| 7 The skew | Which rule gets the skew right | Bridge to the data | Excellent, and the least expected part. Announce it in the abstract |
| 8 Data and design | Quotes, smiles, clock, hidden expiries, errors | | Clear. Use the same words for the designs everywhere |
| 9 Results | Three rounds, maturity, condition, rules, money, clock | | Reorganize (below) |
| 10 Discussion | Summary and next steps | | Fix 3.8, add the limits |
| Appendix A | Proofs | | Correct. A.3 to A.5 are dense but complete |

**Paragraphs that should change.**

- *Introduction, lines 183–184.* It ends on a failed test without saying what
  replaced it. Add "so we use a power of time".
- *Section 3.2, lines 506–527.* The pair identity (3.4) and the condition (3.5)
  after it are used nowhere. Their one consequence, that any smile can be averaged
  with a flat one, follows from Proposition 4.1: the average is λv plus a
  constant. Move it there and drop 20 lines.
- *Section 3.2, theorem.* (near) and (far) in one statement are hard to read. Most
  readers want the case of straight wings, which is now a sentence (436–441). Make
  it a corollary.
- *Section 6.2.* The proposition is correct and its proof takes 30 lines, for a
  coordinate that few use. A remark with the numbers of lines 836–838 is enough,
  and the proof can go to a supplement.
- *Proposition A.2.* It is a refinement of Le Floc'h's condition that nothing else
  uses. Either drop it, or use it: report its margin on the data next to the zero
  failures of 3.2.
- *Section 9.* The rounds are the history of the work. Suggested order: (1) which
  level at the money, with the failed round as the reason for (8.1); (2) at the
  same level, which coordinate, with Table 2 and one new column; (3) at which
  maturities, with the skew; (4) what it is worth. One paragraph in section 8
  describes the rounds and says which claims failed. Keep that honesty: it is
  rare, and it will be liked.
- *The money part, lines 1243–1298.* The products on one date hardly move, so one
  sentence covers them. Keep four rows of Table 5: the forward start and the local
  volatility at −2, 0 and +2 standard deviations.
- *Lines 1305–1319.* "The first two weeks" is a long account of a test that could
  not decide. Three sentences.

**Notation.** `p` is the slope of the smile, the exponent in (8.1) and nearly the
price rule P. `X` has four meanings, `A` has three, and `a` is a level, a scale,
an intercept and V² − kVV'. Rename the exponent and the function A(w) at least.
The word "jet" appears in the proof of Theorem 3.2 before it is defined.

## 5. The trader's reading

- **Would I use it?** On listed SPX expiries, no difference. For a fixed-tenor
  grid, a thin single name, a long-dated gap or anything that feeds a local
  volatility model, yes, because no test is needed and the skew comes out right.
- **What I would ask first.** The benchmark at the same level (3.1), errors in
  volatility points next to half-spreads, and the first two weeks. There the new
  rule is 11% and 12% worse on SPX 2026 than equal strike at the same level. The abstract should say
  "beyond two weeks".
- **What the theorem gives me that a test does not.** I can move the clock, stress
  it or put a jump on an earnings date, and the surface stays clean. That is the
  best practical sentence in the paper and it is hidden in section 4.1.
- **Hidden expiries keep their own forward.** Section 8 says it. On single stocks
  the forward and the dividends are part of the problem, and strikes no longer
  scale with the forward when dividends are in cash. The ordering of smiles in k
  is then not the calendar condition. Worth a sentence with the next steps.
- **Single stocks.** The abstract, Table 1 and section 4.1 speak of events, and no
  event is tested. The protocol already mentions a pilot in which the rules tied
  when the release lies between the two fitted expiries. Run the planned test
  before submission, or say in the discussion that the pilot was a tie.

## 6. The engineer's reading

**The pull request is clean**: small, additive, no change to the library, CI
green. The evidence code on the other branch is careful, and it reproduces.

1. **The paper cannot be checked from this branch.** The footnote at line 1016
   points to `docs/paper/protocol.md`, and the comments to CSV files and modules
   that are only on `paper/evidence`. Merge order: #13, evidence, then this. Until
   then, name the branch in the pull request.
2. **`.gitignore` hides the protocol.** `docs/paper/*` with exceptions for `.tex`,
   `.bib` and `checks/` also matches `protocol.md` (`git check-ignore` confirms).
   After the merge a new Markdown file there would be ignored without a word. Add
   `!docs/paper/*.md`.
3. **The current code no longer gives all of Table 2 for bitcoin 2025.** Since the
   third round, the coins run on the clock with slower weekends, and the calendar
   clock is kept for the full chain only. So the rows for factors 2.2 and 5 come
   out as 0.711 and 0.627, and 1.713 and 1.153, not as printed. The
   protocol names the commit of each round, so the numbers can be recovered. Put
   it in the comment above the table too, or make the clock an argument.
4. **Nobody runs the proofs.** `docs/paper/checks` is outside pytest, CI and ty,
   and no make target runs it. "Exact checks" is on the title page, so they should
   not rot. Add `make paper-checks` and a CI job for changes in `docs/paper/`.
5. **`algebra.py` is a computer algebra system of 133 lines.** It is correct, but
   a reader has to trust it before trusting the proofs. In sympy the identities
   behind Theorems 3.2, 3.3 and 6.1 and Proposition 5.1 take 130 lines and 5
   seconds (`identities.py`), and need no algebra of our own. `powers.py` alone
   takes 18 seconds.
6. **Tables are typed by hand.** The comments name the CSV behind each one. Let
   `rules-report` write the rows as `.tex` files and `\input` them.
7. **Smaller points.** `strike.py` holds three topics in 252 lines (criterion,
   event, impossibility): split it. `constant.py` uses `assert` for its checks,
   which `python -O` removes, where the others raise `SystemExit`. Its bisections
   take 300 steps at 90 digits; a secant method would cut its 38 seconds.

`feat/rays` puts the rule into the library. I did not review it here. It should be
merged before the preprint, because the title page sends readers to the
repository.

## 7. Venue

One paper, the academic one.

| Journal | For | Against |
|---|---|---|
| **Quantitative Finance** | Theorem, data and practice in one paper; Gatheral and Jacquier's SSVI paper appeared there | Results have to be shorter |
| **SIAM J. Financial Mathematics** | The sharp constant and the converses count | The data counts less; move half of section 9 to a supplement |
| Mathematical Finance | Fukasawa 2012 and Lee 2004 are there | The proofs are elementary; the data would be cut |
| Finance and Stochastics | Tehranchi 2020 is there | Same, more so |

I would send it to *Quantitative Finance* at about 20 pages with proofs, down from
28. The cuts of section 4 give most of that.

## 8. Order of work

1. Write to Lucic, and read Andreasen and Huge.
2. Abstract, discussion, failure count, two-event example (`snippets.tex`).
3. Reorganize section 9 and add the column at the same level.
4. `.gitignore`, `make paper-checks`, the commit behind each table.
5. Single stocks, or a sentence on the pilot.
6. #13, evidence, `feat/rays`, this pull request, then arXiv without the source
   comment.
