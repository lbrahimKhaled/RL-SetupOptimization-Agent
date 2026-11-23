# A2 round 2 — two-head OCD critic, actor update, and the first setup-agent loop in OCD

Status: APPROVED WITH AMENDMENTS — binding amendments in `docs/specs/A2_round2_review.md` override this text where they differ, except where §0b below (Ibrahim) overrides them (23 Nov 2026). Branch `a2-pilot`. Builds on round 1
(`docs/results/a2_pilot.md`) and the A1 actor (`actor-a1`, `docs/results/actor_a1.md`).

## 0. Ibrahim's decisions (23 Nov 2026)
1. Crashes are discarded: the driven score uses clean completed flying laps only; a crashed lap never enters a
   mean. A setup with no clean lap has no driven score (it is not given a penalty value).
2. The driven score uses the best checkpoint (10k or 20k; chosen on the separate selection episode, round-1
   review A5).
3. Both numbers are used: every setup gets its **QSS lap** (deterministic, always available) and, when driven, its
   **driven lap**.
4. The critic predicts both: **two heads**, one for the QSS lap, one for the driven lap. The actor maximises the
   driven-lap head; the QSS head is a shared learning signal (setups without clean laps still teach it).
5. Earlier decisions stay: scoring protocol of round 1 (20k fine-tune, α frozen, R5 corner units with rebuilt
   speed fields, 1 det 6-lap + 10 stochastic laps); TD3's game critic = C3 T0 critic 1 (realism prior); hard rule
   (all 15 knobs).

## 0b. Ibrahim's answers to the review (23 Nov 2026)
6. Sizes: as recommended — QSS batch ~1,000 + ~100 per round; 20 driven setups per round (2 R5 controls on new
   seeds, 12 actor proposals, 6 perturbations of the incumbent) + 6 confirmation jobs (top 3 × 2 seeds); up to 3
   rounds under the review's stop rule.
7. Driven label: a setup must produce **7 clean laps, however many attempts it takes**. Implementation (lead):
   after the fine-tune, run stochastic 1-lap episodes with fresh eval seeds until 7 are clean, capped at 30
   attempts; the driven label is the mean of those 7 clean laps (the best lap of the 7 is logged too); the number
   of attempts and the clean rate are stored. Fewer than 7 clean laps in 30 attempts → no driven label (QSS
   only), flagged "unreliable". The det 6-lap episode is still run and logged (headline/tie-break, review B1),
   but the driven label is the 7-clean-lap mean. This replaces the review's minimum-clean-count proposal; the
   gap is taken against the R5 control scored the same way.

## 1. Labels
- Driven label y_drv = (mean clean flying lap of the kept checkpoint, det and stochastic clean laps pooled with
  the det laps first — exact pooling rule for the architect) as % gap to the fine-tuned R5 control mean (clean
  laps only). Missing if no clean lap.
- QSS label y_qss = QSS lap of the setup as % gap to the R5 setup's QSS lap.
- Round-1 jobs are re-scored under rule 0.1 (no re-runs; per-lap data is stored).

## 2. Data acquisition
- **QSS batch (cheap, ~1 min per setup):** ~300 feasible setups — the A1 actor's proposals over all styles and
  seeds, small perturbations around the best round-1 setups, the critic's top real Barcelona setups, one-knob
  sweeps around R5 (±0.15, ±0.3 p for all 15 knobs), and a space-filling sample of the round-E support box.
  QSS only, no driving.
- **Driven batch per round (~4 min per setup):** the actor's proposals after its update + 2 R5 controls per
  round (shared seeds), ~20 jobs per round.

## 3. Two-head OCD critic
- Input: p (15 knobs, normalised) and the game critic's q1(p) at (Barcelona, median style, uniform ĝ) as a fixed
  feature (the realism prior). Driver and track are fixed in A2 (R5, Barcelona), so no style/track input.
- Body: shared MLP 2 × 64 ReLU → two outputs (ŷ_qss, ŷ_drv). TD3 twins: two independently initialised copies;
  Q1 = twin 0. Loss = MSE(ŷ_qss, y_qss) + MSE(ŷ_drv, y_drv) on rows where y_drv exists; weight decay and early
  stopping by K-fold CV (sizes are small).
- Evaluation: K-fold CV R² and Spearman per head; driven-head accuracy with and without the QSS head (does the
  shared signal help?); with and without the game-critic feature (does the game prior help?).

## 4. Actor update
- Start from the A1 actor (seed 0..4), state fixed (Barcelona, median style, uniform ĝ).
- Objective as A1 (D1, D4 calibration): −λ·Q1_drv + BC to the anchor set; anchor set = the top 25 % OCD-driven
  setups (clean) ∪ the A1 game top set; α = 1 (A1 winner).
- Feasibility: K_b ≥ 0 and lift warnings as A1 D8.
- Proposals for the next driven batch: 5 seeds × best of their outputs, plus 3 small perturbations of the current
  best driven setup.

## 5. Loop and stop rule
Round k: train critic on all data → update actor → QSS-score and drive its proposals → add to data. Rounds 2–4
in this stage. Stop early if a round's best driven setup does not improve on the best so far by more than the
pooled seed noise.

## 6. Report
Per round: critic CV per head, best driven lap vs R5 control (paired), best QSS lap, actor vs perturbation vs
lookup, and where the proposals moved (knob by knob). Honest limits: one driver (R5), one track, fine-tune noise
~0.3 s (round 1).

## 7. Open for Ibrahim (numbers, PROJECT_CONTEXT 11.8)
QSS batch size (~300 proposed), driven setups per round (~20 proposed), number of rounds (3 proposed).

## 0c. Ibrahim decision after round 2 (23 Nov 2026)
8. The forward critic check of the stop rule (review B17) is judged on the new setups of the round only (not on R5 controls or re-seeded earlier setups, whose differences are seed noise). Round 2: Spearman +0.46 on 18 new setups, so the loop continues with round 3.
