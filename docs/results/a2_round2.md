# A2 rounds 2-3: two-head OCD critic, actor update, setup loop in OCD

23 Nov 2026. Two loop rounds ran (rounds 2 and 3). The stop rule ended the loop after round 3, so round 4 did not run.

## Short answer
- The best confirmed setup is pert4 from round 3, a small move (0.40) of the round-2 winner lookup02. Over 3 seeds it is 1.05 s faster than the fine-tuned R5 control, with a clean rate of 0.93.
- Round 2's winner, lookup02, is a real game setup from round 1. Over 3 seeds it is 0.82 s faster than R5, and it was clean in every attempt.
- pert4 beats lookup02 by 0.23 s. That is below the noise threshold of 0.33 s, so it is not a confirmed improvement.
- The actor's own proposals did not pay off. They delivered 0.22 s (round 2) and 0.19 s (round 3) on average. None clearly beat the setup it started from; the best, round 3's prop02, matched its anchor lookup04 (-0.70 s vs -0.67 s).
- What worked was the region around lookup02. Moves of lookup02 (radius 0.45, ranked by the critic) delivered 0.89 s on average.
- The critic overclaims. Proposals claimed about 1.6-1.9 s and delivered about 0.2 s.
- The critic's ranking of new setups was +0.46 after round 2 and -0.14 after round 3.
- Stop: round 2 continued (it improved on R5, and the critic check was positive). Round 3 stopped, failing both tests: 0.23 s gain against a 0.33 s threshold, and a critic check of -0.14.

## What was done
- Label (Ibrahim's rule): after the fine-tune, stochastic one-lap runs with seeds 0, 1, 2, ... until 7 are clean, at most 30. The label is the mean of the 7 clean laps, as a % gap to the R5 control scored the same way.
- A setup with fewer than 7 clean laps in 30 gets no driven label ("unreliable"). It still has its QSS label.
- The control mean is the mean over fine-tuned R5 seeds of each seed's 7-lap mean. The frozen R5 is never the control.
- The deterministic 6-lap run is still run and logged (headline, tie-break).
- Round 1 was re-scored with the stored kept checkpoints. No new fine-tunes. Extra seeds were run where needed. The repeat job was dropped.
- Every stored checkpoint was found, and each one's digest matched the one logged in round 1.
- Determinism check before round 2: 8 round-1 jobs re-run at 8 processes. All bit-identical to round 1. Round 2 ran at 8 processes.
- QSS batch: 937 feasible setups, fixed by rule and hashed before round 2. Four had a failed QSS lap and were left out.
- Two-head critic: one shared body (2 x 64). The QSS head predicts the QSS lap. The driven head is the QSS head plus a small correction.
- Inputs: the 15 knobs and the game critic's score. Two twins, each on its own bootstrap of the driven rows.
- Actor: one run per anchor, from the A1 actor's output, pulled toward that anchor. Anchors are the top 25 % of reliable driven setups (9 of 36).
- Every output is pulled back into a ball of radius 0.3 around the nearest anchor, then made feasible.
- Each round had two waves. Wave 1 had 20 jobs: 2 R5 controls on new seeds, 12 actor proposals and 6 moves of the incumbent at the trust radius, ranked by the critic.
- Wave 2 brought the wave-1 top 3 to 3 seeds (6 jobs). In round 2 it also brought round 1's top 3 to 3 seeds (6 more jobs).
- Stop rule, after each round:
  - continue only if the best newly confirmed setup beats the incumbent by more than 2 x seed noise x sqrt(2/3);
  - and only if the critic used in the round ranks the round's new setups better than chance (Spearman above 0).
  - The second test uses the new setups only, by Ibrahim's decision after round 2. R5 controls and re-seeded older setups differ only by seed noise.
- Gaps in the round-2 tables are against the control at the close of round 2 (87.56 s, 7 seeds). After round 3 the control is 87.57 s (9 seeds), which moves them by under 0.01 s.

## Round-1 re-score
- 51 fine-tuned jobs. 44 have a driven label.
- Unreliable: random 1-5 (0-3 clean in 30) and two person-style actor proposals (4 and 5 clean in 30).
- 17 jobs needed more than their 10 stored runs. Three person setups needed 24-29 attempts.
- Control (5 seeds): 87.54 s. Seed noise of the label: 0.15 s (8 dof). Det noise in round 1 was 0.28 s.
- Under this label, real game setups lead: lookup04 -0.90 s, lookup02 -0.68 s, lookup08 -0.49 s (one seed each).
- Under the round-1 det score, no setup beat R5. The stochastic label has less seed noise (0.15 s vs 0.28 s).

## Round 2: critic (grouped 5-fold CV)
Rows: 941 QSS, 44 driven (36 setups). Driven RMSE in s. QSS R2 is shown on all rows and on the rows outside the space-filling sample.

| arm | driven R2 | driven Spearman [95 % CI] | driven RMSE s | QSS R2 all / outside space-fill |
|---|---|---|---|---|
| residual (primary) | 0.86 | 0.81 [0.62, 0.91] | 1.15 | 0.87 / 0.98 |
| free two-output | 0.87 | 0.66 [0.39, 0.83] | 1.11 | 0.90 / 0.99 |
| residual, no game score | 0.83 | 0.74 [0.51, 0.88] | 1.25 | 0.88 / 0.99 |
| driven-only (no QSS head) | 0.85 | 0.72 [0.50, 0.85] | 1.18 | - |
| constant | -0.03 | -0.07 | 3.11 | - |
| ridge on knobs | 0.75 | 0.59 | 1.52 | - |
| 3-number (QSS + distance) | -0.09 | 0.52 | 3.19 | - |
| GP with ARD | 0.49 | 0.66 | 2.18 | - |

- The MLP beats the 3-number baseline clearly, so the actor used the MLP.
- The QSS head helps ranking (0.81 vs 0.72 without it). So does the game score (0.81 vs 0.74). The CIs overlap.
- These CV numbers are driven by the slow person setups (+6 to +12 %). The forward test below is the honest one for the top.
- QSS gate: on all QSS rows the QSS head reaches R2 0.87, below the 0.9 gate. All of the error is in the 197 random setups. Without them R2 is 0.98-0.99.
- Bigger bodies did not help (0.86-0.88). The gate was applied outside the random sample. This is flagged below.

## Round 2: wave 1 (single seeds, gap to the control in s; negative = faster)

| job | from | claim s | measured s | clean rate | QSS % |
|---|---|---|---|---|---|
| R5 seed 5 / 6 | control | - | +0.13 / -0.01 | 1.00 / 1.00 | 0 |
| prop03 | lookup08 | -1.90 | -0.57 | 1.00 | -2.11 |
| prop02 | lookup02 | -1.93 | -0.43 | 1.00 | -2.47 |
| prop07 | a3_person4 | -3.32 | -0.40 | 1.00 | -2.09 |
| prop05 | lookup01 | -2.33 | -0.33 | 1.00 | -2.61 |
| prop06 | ride height front down | -1.50 | -0.26 | 0.88 | -0.25 |
| prop01 | lookup04 | -2.01 | -0.21 | 1.00 | -2.42 |
| prop12 | camber rear down | -0.42 | -0.20 | 0.88 | -0.16 |
| prop08 | lookup03 | -1.77 | -0.17 | 0.78 | -2.37 |
| prop10 | lookup10 | -1.76 | -0.09 | 1.00 | -2.15 |
| prop09 | rake down | -1.40 | -0.08 | 1.00 | -0.21 |
| prop11 | brake bias up | -1.27 | +0.03 | 0.78 | +0.14 |
| prop04 | a0_median | -3.20 | +0.12 | 1.00 | -2.08 |
| pert1-6 | R5, radius 0.3 | -1.06 to -0.74 | -0.16 to +0.75 | 0.35-1.00 | -0.36 to +0.60 |

- All 20 jobs got a driven label. One perturbation needed 20 attempts.
- Proposals: mean claim -1.90 s, mean measured -0.22 s, rank agreement 0.35 (n 12).
- Perturbations of R5: mean claim -0.84 s, measured +0.26 s, rank agreement 0.03 (n 6). Moving R5 at random by 0.3 does not help.
- 2 of the 12 kept proposals hit the trust-region edge (21 % of all 42 candidates). None needed the feasibility repair.

## Round 2: confirmations (3 seeds each)

| setup | seeds | mean gap s | clean rate |
|---|---|---|---|
| lookup02 (game) | 1, 5, 6 | -0.82 | 1.00 |
| lookup04 (game) | 3, 5, 6 | -0.67 | 0.88 |
| lookup08 (game) | 2, 5, 6 | -0.52 | 0.93 |
| prop03 (actor, from lookup08) | 5, 6, 11 | -0.32 | 0.93 |
| prop02 (actor, from lookup02) | 5, 6, 11 | -0.27 | 0.86 |
| prop07 (actor, from a3_person4) | 5, 6, 11 | -0.12 | 0.90 |

- Control after round 2: 87.56 s over 7 seeds. Seed noise: 0.21 s (22 dof). Stop threshold 2 x 0.21 x sqrt(2/3) = 0.35 s.
- Winner's curse: the wave-1 top 3 lost 0.25, 0.16 and 0.28 s on confirmation. The review expected 0.2-0.3 s.
- lookup02 against the same-seed control: -0.88, -1.07, -0.80 s (seeds 1, 5, 6).
- Its det headline is -0.59 % (about -0.5 s). On the det run, lookup04 is -0.26 % and lookup08 0.0 %.
- Clean rate vs critic error: Spearman -0.08. No sign that the critic rewards fragile setups.

## Round 2: where the setups moved
- lookup02 vs R5 (2.47 away in knob space):
  - front ride frequency 4.2 -> 5.0 Hz, rear 3.4 -> 2.75 Hz;
  - roll stiffness 400 -> 532 kN m/rad, front share 0.40 -> 0.38;
  - front ride height 35 -> 24 mm, rake 50 -> 21 mm;
  - aero level 0.50 -> 0.64, aero front share 0.54 -> 0.49;
  - brake bias 0.58 -> 0.52;
  - camber -3.5 deg front, -2.0 deg rear (R5: 0);
  - rear toe -0.1 deg, coast lock 0.2.
- Actor proposals vs their anchors (largest mean moves, in knob units of the normalised box):
  - rear camber +0.10 (less negative);
  - front camber -0.08 (more negative);
  - roll stiffness front share -0.08;
  - front ride frequency +0.07;
  - front toe +0.06.
- These moves did not pay off. Each proposal drove slower than its anchor, by 0.2-0.6 s.

## Round 2: stop decision
- Improvement test: passed. lookup02 beats the incumbent (R5) by 0.82 s, against a threshold of 0.35 s.
- Critic test on the 18 new setups: Spearman +0.46, CI [-0.01, 0.83]. Passed.
- The same check on all 32 round-2 runs gives -0.05; it is logged but does not decide.
- So round 3 ran, with lookup02 as the incumbent and the trust radius raised to 0.45.

## Round 3: what changed
- QSS batch: 100 more setups around round 2's top 3 (lookup02, lookup04, lookup08).
- Critic trained on rounds 1-2: 1,059 QSS rows, 76 driven rows, 54 driven setups.
- Anchors: the top 25 % of reliable setups (14). Four of them are round-2 proposals (R2 prop02, prop03, prop05, prop06).
- Step size 1 again: a median 0.31 from the anchors, against a radius of 0.45. No proposal hit the trust-region edge, and none needed the feasibility repair.
- Controls on seeds 7 and 8. Proposals and moves alternate seeds 7 and 8.

## Round 3: critic (grouped 5-fold CV)

| arm | driven R2 | driven Spearman [95 % CI] | driven RMSE s | QSS R2 all / outside space-fill |
|---|---|---|---|---|
| residual (primary) | 0.88 | 0.68 [0.50, 0.81] | 0.85 | 0.85 / 0.99 |
| free two-output | 0.92 | 0.69 [0.52, 0.83] | 0.71 | 0.86 / 0.99 |
| residual, no game score | 0.86 | 0.67 [0.49, 0.80] | 0.94 | 0.84 / 0.99 |
| driven-only (no QSS head) | 0.91 | 0.69 [0.52, 0.82] | 0.76 | - |
| constant | -0.05 | -0.32 | 2.54 | - |
| ridge on knobs | 0.76 | 0.55 | 1.22 | - |
| 3-number (QSS + distance) | -0.00 | 0.48 | 2.48 | - |
| GP with ARD | 0.71 | 0.55 | 1.34 | - |

- The MLP arms still beat every baseline. With more data the arms are now level. The QSS head and the game score no longer add ranking (0.68-0.69 for all four).

## Round 3: wave 1 (single seeds, gap to the control in s; negative = faster)

| job | from | claim s | measured s | clean rate | QSS % |
|---|---|---|---|---|---|
| R5 seed 7 / 8 | control | - | -0.00 / +0.03 | 1.00 / 1.00 | 0 |
| prop02 | lookup04 | -2.01 | -0.94 | 1.00 | -2.26 |
| prop01 | lookup02 | -1.62 | -0.79 | 1.00 | -1.81 |
| prop11 | R2 prop02 | -2.31 | -0.49 | 1.00 | -2.44 |
| prop07 | a1_median | -0.74 | -0.26 | 1.00 | -1.91 |
| prop10 | a3_person4 | -1.30 | -0.22 | 1.00 | -2.09 |
| prop12 | R2 prop06 | -0.93 | -0.17 | 0.88 | -0.85 |
| prop08 | R2 prop03 | -2.43 | -0.15 | 1.00 | -2.55 |
| prop04 | a0_median | -0.76 | -0.01 | 1.00 | -1.95 |
| prop05 | lookup01 | -2.19 | -0.01 | 0.54 | -2.56 |
| prop03 | lookup08 | -2.16 | +0.04 | 1.00 | -2.56 |
| prop06 | R2 prop05 | -2.37 | +0.18 | 1.00 | -2.70 |
| prop09 | ride height front down | -0.89 | +0.50 | 0.58 | -0.86 |
| pert1-6 | lookup02, radius 0.45 | -1.71 to -1.24 | -1.13 to -0.77 | 0.64-1.00 | -2.36 to -1.03 |

- All 20 jobs got a driven label.
- Proposals: mean claim -1.64 s, measured -0.19 s, rank agreement -0.09 (n 12).
- Moves of lookup02: mean claim -1.43 s, measured -0.89 s, rank agreement -0.14 (n 6). All six are faster than R5 by 0.77 s or more.
- Round 3's wave-1 top 3 are pert4 (-1.13 s), pert3 (-0.95 s) and prop02 (-0.94 s).

## Round 3: confirmations (3 seeds each)

| setup | seeds | gap per seed s | mean gap s | clean rate |
|---|---|---|---|---|
| pert4 (move of lookup02) | 7, 8, 11 | -1.08, -1.13, -0.92 | -1.05 | 0.93 |
| pert3 (move of lookup02) | 7, 8, 11 | -0.95, -0.99, -0.74 | -0.90 | 1.00 |
| prop02 (actor, from lookup04) | 7, 8, 11 | -0.44, -0.94, -0.71 | -0.70 | 0.80 |
| lookup02 (incumbent, round 2) | 1, 5, 6 | -0.70, -0.94, -0.81 | -0.82 | 1.00 |

- Control after round 3: 87.57 s over 9 seeds; the seeds range from -0.16 to +0.17 s. Seed noise: 0.20 s (30 dof). Threshold 0.33 s.
- Winner's curse: the top 3 lost 0.08, 0.05 and 0.24 s on confirmation.
- pert4's det headline is -1.05 %, about -0.9 s, the best det result so far. lookup02's is -0.58 %.

## Round 3: where the setups moved
- pert4 vs lookup02 (0.40 away in knob space):
  - brake bias 0.52 -> 0.54;
  - rake 21 -> 12 mm;
  - aero level 0.64 -> 0.55;
  - front ride height 24 -> 20 mm (its lower bound);
  - front ride frequency 5.0 -> 4.6 Hz;
  - front toe 0 -> -0.05 deg.
- The six moves of lookup02 share a direction:
  - front toe more negative (-0.14 in knob units);
  - brake bias more forward (+0.13);
  - rear ride frequency up (+0.12);
  - aero level down (-0.09).
- Actor proposals vs their anchors:
  - brake bias +0.10;
  - front toe -0.10;
  - roll stiffness front share -0.09;
  - both locks -0.08.

## Round 3: stop decision
- Improvement test: failed. pert4 beats the incumbent lookup02 by 0.23 s, under the 0.33 s threshold.
- Critic test on the 18 new setups: Spearman -0.14. Failed. On all 26 round-3 runs it is +0.04 (logged only).
- So the loop stopped after round 3. The incumbent stays lookup02; pert4 is the best measured setup but not a confirmed improvement over it.

## Claimed vs measured, both rounds
| round | group | n | mean claim s | mean measured s |
|---|---|---|---|---|
| 2 | actor proposals | 12 | -1.90 | -0.22 |
| 2 | moves of R5 (r 0.3) | 6 | -0.84 | +0.26 |
| 3 | actor proposals | 12 | -1.64 | -0.19 |
| 3 | moves of lookup02 (r 0.45) | 6 | -1.43 | -0.89 |

## Limits
- One driver (R5), one track. The label is a stochastic one-lap run from the run-in, about 2 s slower than a flying lap.
- Seed noise of a 3-seed mean is about 0.12 s. Differences under 0.35 s between confirmed setups are not resolved.
- The critic's driven head is fitted on 36 setups (round 2) and 54 setups (round 3). It is steep near the top, hence the overclaims.
- The gains found come from the region around good real game setups. The actor's own step away from its anchor has not helped in either round.
- The actor's step size uses the A1-review gradient calibration, not the review's literal formula (flagged below).

## Departures from the written plan (all flagged in the coder report)
- QSS gate applied outside the random space-filling sample (0.98). On all rows it is 0.87.
- Actor step size: the literal formula left every allowed step size 2.2-2.4 away from the anchors, against a radius of 0.3. The A1 gradient calibration was used instead. Its step sizes 0.5 and 1 stay inside; 1 was used.
- A failed QSS solve (lap above 1.2 x R5's) is dropped from the QSS rows.
- Anchors and confirmed claims use "reliable" (7 clean in at most 30) as the clean-rate floor. No 8/10 floor.
- Round-3 QSS batch: the planned sweeps around round 2's top 3 were already in the first batch. The batch was filled with moves around them to 100 new setups.

## Follow-up to the round-3 stop

The archived round-3 summary was reproduced from the job lists, stored
lap results and saved critic. Only the 18 newly driven setups entered each
round's rank check. Each setup contributed its mean over reliable seeds.
Spearman was +0.463 in round 2 and −0.135 in round 3.

### What the critic learned

These retrospective checks use the same 18 setups per round. The nearest
setup prediction uses the mean driven lap of the closest reliable setup
from a prior round, using Euclidean distance in the normalized 15-knob
space. The two critic outputs come from the saved models for each round.
Their lap predictions use the R5 control mean available at training time.
QSS times come from the logged setup-specific solves.

| Score | Round 2 Spearman | Round 3 Spearman |
|---|---:|---:|
| Critic used for the proposals (twin 0) | +0.46 | −0.14 |
| Second critic (twin 1) | +0.79 | +0.24 |
| Mean of both critics | +0.64 | −0.04 |
| Nearest previously driven setup | +0.81 | +0.51 |
| Exact QSS lap time | +0.65 | −0.47 |

Twin 0 predicted laps 1.55 s too fast on average in round 2 and 1.17 s
too fast in round 3. The nearest previously driven setup was optimistic
by 0.10 s and 0.08 s respectively. It assigned five of the six round-3
perturbations the same prediction because their nearest measured setup
was `lookup02`. It is a useful reference for judging a region, with
little resolution within that group. The alternatives were scored after
the fact on candidates selected by twin 0. Their numbers cannot
establish how well they would select a new batch.

The strong grouped validation scores describe ranking across a broader
mix of setups. The forward scores show what happened on the candidates
the optimizer actually proposed. The QSS head's grouped CV R² was 0.87
and 0.85 on all rows and 0.98 and 0.99 outside the space-filling sample.
The pilot used the latter scope as the recorded exception to B10.

### Fresh comparison of `lookup02` and `pert4`

Six follow-up jobs used the original 20k-step R5 fine-tune, checkpoint
selection and 7-clean-lap scoring. Each setup ran on fine-tune seeds 12,
13 and 14, which were unused in the pilot. The setup vectors, seeds and
paired analysis were fixed before launch. The R5 checkpoint, simulator
code version and critic bundle matched the archive.

| Fine-tune seed | `lookup02` clean-lap mean | `pert4` clean-lap mean | `pert4` gain | Clean stochastic attempts, `lookup02` / `pert4` | Deterministic flying laps completed, `lookup02` / `pert4` |
|---|---:|---:|---:|---:|---:|
| 12 | 86.732 s | 86.499 s | 0.233 s | 7/7 / 7/7 | 5/5 / 0/5 |
| 13 | 86.772 s | 86.305 s | 0.466 s | 7/7 / 7/7 | 5/5 / 5/5 |
| 14 | 86.951 s | 86.463 s | 0.488 s | 7/7 / 7/9 | 5/5 / 4/5 |

Mean paired gain was 0.396 s. The descriptive paired 95% Student-t
interval was 0.044 to 0.748 s across three seeds. `pert4` was faster
on completed stochastic laps for every pair. `lookup02` completed all
three deterministic episodes and `pert4` completed one. The deterministic
episode ends at a crash, so the flying-lap counts indicate how far each
episode got. The two stochastic failures for `pert4` on seed 14 were
off-track exits.

The follow-up adds independent fine-tune seeds to the speed comparison
and exposes the reliability tradeoff. The historical round-3 stop and
incumbent are recorded as before. Selecting a reference setup for the
next stage now depends on whether to prioritize the seven-clean-lap
score or full deterministic episode completion.

The frozen manifest, per-job provenance, results and analysis are under
`runs/a2_pilot/followup_round3_pair/`. The manifest hash is
`a3c7585a2b376000e05079375eb64e14e4fbe981b26bc77f59702cc8d317dba4`.

### Runner corrections

The runner now requires complete job results before selecting confirmation
candidates or closing a round. A worker failure exits the acquisition
command with the failed job IDs. Successful job results are available for
a retry. The critic only publishes a checkpoint after passing the QSS
gate. A rejected checkpoint from an older run blocks a retry until it is
archived. New validation reports record the gate result for the actor
region and for all QSS rows.

The forward stop check requires a finite positive rank correlation on
new setups, using the score that actually selected them. If the actor
uses the three-feature baseline, its validation uses the learned
held-out QSS predictions available to the actor at scoring time. The
exact-QSS comparison remains in the report. Every acquisition entry
point for a later round checks the previous round's continuation
decision and the round cap.
