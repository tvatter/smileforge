# Scripts of the second review

| Script | What it does | Needs |
|---|---|---|
| `white.py` | White's rule fails next to flat smiles: proof of the formula, and two smiles | sympy, mpmath |
| `events.py` | Lemma A.2 on 400 random laws, also with default | NumPy, SciPy |
| `logcheck.py` | Random test of the condition for averages of log V | NumPy |
| `logrule.py` | How many pairs of market smiles satisfy it | the code of #15, snapshots |
| `score.py` | The chains `cycle`, `one-out`, `monthlies` and `thin` on the snapshots of 2025 | the code of #15, snapshots |
| `analyze.py` | Tables, intervals, days with arbitrage, White's rule with rays as fallback | output of `score.py` |

The last three were run at commit 4e5ecc5 of `paper/evidence` with `SMILEFORGE_DATA` set.
