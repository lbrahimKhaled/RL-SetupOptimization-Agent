# A3 S4a: offline replay test of the selection aggregator

Spec: `docs/specs/A3_single_track_final.md` §6 (S4a). Run: `scripts/a3_s4a.py --procs 8` (CPU, 65 s wall), output
`runs/a2_pilot/a3_s4a/s4a_result.json`. Code: `rlsetup/a3/s4a.py`, `rlsetup/a3/ensemble.py`.

**Decision: the default stays. The S4 selection score is `lcb_1` (ensemble mean − 1·std).** No arm has a lower
top-3 regret than `lcb_1` on all three folds.

## Setup
- Critic: the A3 5-member residual two-head ensemble (inputs p + z-scored game q1). Each member has its own seed
  (0–4) and its own group bootstrap of the driven rows. Fixed settings w_drv 1 and 4,000 steps (A2's round-3 CV
  choice); these are the same settings S4 uses. There is no per-fold CV.
- R5 forward folds (A2 rounds, driver R5). Fold k trains on rounds before k and scores the 18 setups first driven in
  round k. Their measured label is the mean of their reliable round-k seeds; most have 1 seed.
  - k = 2: 44 driven rows, 941 QSS rows (A2 batch r2).
  - k = 3: 76 driven rows, 1,059 QSS rows (r2 + r3).
- R6b leave-one-setup-out at K* = 10k. It uses 19 setups from S1 D-1 / D-2 / D-3 and the S2 ablations. Their
  measured label is the mean over their reliable 10k seeds (1–8 seeds). The held-out setup loses its driven rows and
  its QSS row.
  - QSS rows: the A2 batches plus the QSS lap of every training setup. The base setup (bcn_f1_best) and car are the
    same as R6b, and QSS does not depend on the driver.
- Metric: top-3 regret [s] = mean measured label of the arm's 3 best-scored setups minus the mean of the 3 best
  measured setups (0 = perfect). In brackets: Spearman of score vs measured label.

## Result
| arm | R5 k = 2 | R5 k = 3 | R6b LOO | mean regret |
|---|---|---|---|---|
| q1 (member 0) | 0.197 (+0.54) | 0.799 (−0.14) | 0.108 (+0.79) | 0.368 |
| qmin (twin min) | 0.049 (+0.75) | 0.206 (+0.24) | 0.108 (+0.78) | 0.121 |
| ensemble mean | 0.197 (+0.64) | 0.799 (−0.26) | 0.043 (+0.81) | 0.346 |
| mean − 0.5 std | 0.168 (+0.67) | 0.586 (−0.36) | 0.043 (+0.83) | 0.266 |
| **mean − 1 std (default)** | **0.049 (+0.72)** | **0.494 (−0.24)** | **0.043 (+0.81)** | **0.195** |
| mean − 2 std | 0.049 (+0.71) | 0.345 (−0.14) | 0.132 (+0.78) | 0.175 |
| nearest measured | 0.042 (+0.81) | 0.167 (+0.51) | 0.143 (+0.67) | 0.118 |
| local ridge (A2 local actor) | 0.091 (+0.64) | 0.596 (−0.48) | 0.023 (+0.73) | 0.237 |

Reading:
- `nearest` and `qmin` are better than the default on the R5 folds but worse on R6b (0.143 / 0.108 vs 0.043).
  `qmin` only ties the default on R5 k = 2 (0.049 each), so it does not count as lower there. `local_ridge` wins
  only on R6b. Under the pre-registered rule nothing replaces `lcb_1`.
- R5 k = 3 is hard for every model arm: Spearman ≤ 0.24, and the default's picks are 0.49 s worse than the best
  three. The best arm there, `nearest`, has 0.17 s regret. The R5 folds have 18 setups with mostly 1 seed each,
  so a 0.1–0.2 s regret difference is about one label's noise (σ ≈ 0.18–0.21 s).
- On R6b all arms put residual_actor and direction_1p75 in their top 3. The default's third pick (direction_1p40)
  costs 0.04 s.
- `nearest` gives tied scores when two test setups share a nearest neighbour: 14 distinct scores of 18 at k = 2,
  10 of 18 at k = 3. Ties are broken by row order.

The result changes only the selection aggregator. The actor still follows Q1 (Q9).
A second run gave bit-identical fold tables (CPU, one torch thread per process).
