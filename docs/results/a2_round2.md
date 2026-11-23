# A2 round 2: two-head OCD critic, actor update, first loop round

23 Nov 2026. One loop round ran (round 2). The stop rule ended the loop after it. Rounds 3 and 4 did not run.

## Short answer
- The best confirmed setup is a real game setup from round 1 (lookup02). Over 3 seeds it is 0.82 s faster than the fine-tuned R5 control. It was clean in every stochastic attempt.
- Two more real game setups also beat R5 when confirmed: lookup04 by 0.67 s and lookup08 by 0.52 s. All three clear the noise threshold of 0.35 s.
- The actor's proposals sit within 0.2-0.3 of these setups. In wave 1 they were 0.22 s faster than R5 on average. The best three, confirmed, were 0.32, 0.27 and 0.12 s faster. None clears the threshold, and none beats the setup it started from.
- The critic overclaims by a factor of about 9. Proposals claimed 1.90 s; they delivered 0.22 s.
- The stop rule fired on the critic. Trained on round 1, it does not rank round 2's labelled runs: Spearman -0.05. The rule says stop at or below 0.
- On the new setups alone, the same critic ranks better: rho 0.46 over 18 setups, CI [-0.01, 0.83]. Which reading the stop rule means is for Ibrahim; see "Open point".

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
- Round 2 had two waves. Wave 1 had 20 jobs: 2 R5 controls (seeds 5, 6), 12 actor proposals and 6 small moves of the incumbent (R5).
- Wave 2 had 12 jobs: the wave-1 top 3, plus round 1's top 3, each brought to 3 seeds.

## Round-1 re-score
- 51 fine-tuned jobs. 44 have a driven label.
- Unreliable: random 1-5 (0-3 clean in 30) and two person-style actor proposals (4 and 5 clean in 30).
- 17 jobs needed more than their 10 stored runs. Three person setups needed 24-29 attempts.
- Control (5 seeds): 87.54 s. Seed noise of the label: 0.15 s (8 dof). Det noise in round 1 was 0.28 s.
- Under this label, real game setups lead: lookup04 -0.90 s, lookup02 -0.68 s, lookup08 -0.49 s (one seed each).
- Under the round-1 det score, no setup beat R5. The stochastic label has less seed noise (0.15 s vs 0.28 s).

## Critic, round 2 (grouped 5-fold CV)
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

## Round 2, wave 1 (single seeds, gap to the control in s; negative = faster)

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

## Round 2, confirmations (3 seeds each)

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

## Where the setups moved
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

## Stop decision
- Improvement test: passed. lookup02 is better than the incumbent (R5) by 0.82 s, against a 0.35 s threshold. The incumbent is now lookup02, and the next trust radius 0.45.
- Critic test: failed. The round-2 critic, scored on all 32 labelled round-2 runs, has Spearman -0.05. The rule stops at <= 0.
- So the loop stopped after round 2.

## Open point for Ibrahim
- The forward test counts all of round 2's runs. That includes R5 controls and re-seeded round-1 setups, whose spread is seed noise only.
- On the 18 new setups alone, rho is 0.46, CI [-0.01, 0.83], positive. Under that reading the loop would continue to round 3.
- Round 3 is ready to start from the stored state: incumbent lookup02, radius 0.45, control seeds 7 and 8.

## Limits
- One driver (R5), one track. The label is a stochastic one-lap run from the run-in, about 2 s slower than a flying lap.
- Seed noise of a 3-seed mean is about 0.12 s. Differences under 0.35 s between confirmed setups are not resolved.
- The critic's driven head is fitted on 36 setups. It is steep near the top, hence the overclaims.
- The actor's step size uses the A1-review gradient calibration, not the review's literal formula (flagged below).

## Departures from the written plan (all flagged in the coder report)
- QSS gate applied outside the random space-filling sample (0.98). On all rows it is 0.87.
- Actor step size: the literal formula left every allowed step size 2.2-2.4 away from the anchors, against a radius of 0.3. The A1 gradient calibration was used instead. Its step sizes 0.5 and 1 stay inside; 1 was used.
- A failed QSS solve (lap above 1.2 x R5's) is dropped from the QSS rows.
- Anchors and confirmed claims use "reliable" (7 clean in at most 30) as the clean-rate floor. No 8/10 floor.
