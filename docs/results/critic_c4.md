# C4 results: cleaned critic data and retrained critics

Stage C4, 23 Nov 2026. Spec: C4_clean_data.md with the binding review C4_review.md (A1–A13). Runs are gitignored.

What C4 did to the data, in the words of the review: the data is **deduplicated, best-of-n bias removed, preset
over-representation capped, session noise down-weighted**. It is not called "clean".

Conventions (as in C3):
- Pair accuracy is the share of same-context setup pairs ranked in the right order by the setup part of critic 3.
  0.5 is chance.
- CIs are 95 %, from a person-cluster bootstrap with 2,000 draws.
- Reported metrics are unweighted, also for the weighted build.

## Summary

- **Cleaning does not change how well the critic ranks setups.**
  - All four contrasts against OLD include 0 on the common test.
  - Their point estimates lie between −0.010 and +0.002.
  - The OLD-defined test agrees.
- **CLEAN_TT and CLEAN_ALL tie.** By the rule frozen before training, CLEAN_TT is the adopted build.
- **No model on a cleaned build passes the TD3-test floor.**
  - On CLEAN_TT, the shuffled-setup placebo gains as much lap time by the referees as T0 and T2 do.
  - On CLEAN_ALL, every ascent loses lap time by the referees. T0 beats the placebo but not a random direction.
  - On OLD (C3), T0 and T2 both passed.
  - The rule does not say what to do in this case. It is an open point for Ibrahim (see the end).
- **The placebo bar is missed by all four cleaned models.**
  - With the guard off, the placebo falls to chance on every build. This is the C3 open point 1 (the guard prior),
    not a leak. The guard was not tuned.
- **The checks agree with the main result.**
  - Best-of-n labels instead of median labels: no difference.
  - A second preset seed: no difference.
  - The per-fold session spread stays within 8 % of its median (the limit is 20 %).

## The pre-registered rule

The rule was written into the run before any job ran. In short:
- **Common test:** every CLEAN_TT row, each scored by the fold that holds its person out. It has 435 Time Trial
  pairs from 136 persons.
- **Second test:** the OLD-defined Time Trial test, with 557 pairs from 136 persons.
- **"Improves"** needs a CI low above 0 on the common test and a positive point on the OLD-defined test.
- **"Worse"** is a CI high below 0.
- **Adoption:** a clean build replaces OLD unless it is worse. CLEAN_TT against CLEAN_ALL goes to the higher one only
  if the CI of the difference excludes 0. A tie keeps CLEAN_TT (Ibrahim).
- **Model within the build:** placebo bar, then the TD3-test floor, then the smaller model, then T0 over T2.
- **Not used for selection:** the best-of-n and second-seed checks, TD3 gain levels across builds, and the guard-off
  placebo.

The score of a model is the pair accuracy of the setup part of its critic 3. Critic 1 at e = 0 gives exactly the
same numbers here.

## Common test

| Model | Pair accuracy | Pairs with \|Δ label\| ≥ σ_TT (188) | OLD-defined test | MAE, s | MAE, % |
|---|---|---|---|---|---|
| OLD T0 | 0.609 [0.562, 0.660] | 0.676 [0.607, 0.746] | 0.599 [0.553, 0.647] | 0.807 | 0.957 |
| OLD T2 | 0.613 [0.559, 0.674] | 0.658 [0.589, 0.729] | 0.600 [0.556, 0.656] | 0.808 | 0.958 |
| CLEAN_TT T0 | 0.602 [0.552, 0.659] | 0.654 [0.580, 0.728] | 0.584 [0.545, 0.633] | 0.757 | 0.899 |
| CLEAN_TT T2 | 0.610 [0.553, 0.677] | 0.661 [0.579, 0.740] | 0.598 [0.556, 0.657] | 0.759 | 0.901 |
| CLEAN_ALL T0 | 0.599 [0.546, 0.660] | 0.638 [0.564, 0.712] | 0.587 [0.548, 0.639] | 0.783 | 0.929 |
| CLEAN_ALL T2 | 0.615 [0.564, 0.680] | 0.658 [0.592, 0.734] | 0.600 [0.557, 0.664] | 0.782 | 0.927 |

- σ_TT is the Time Trial spread of repeated laps, 0.63 %.
- MAE is against the CLEAN_TT labels, so the clean models have a home advantage there. MAE is not part of the rule.
- Per game, F1 25 has 277 pairs and F1 26 has 150. F1 2020 has 8, so its numbers are noise.
  - On F1 25 every model is between 0.598 and 0.638.
  - On F1 26 every model is between 0.551 and 0.604.

## Contrasts (paired, common test)

| Contrast | Common test | OLD-defined test | Verdict |
|---|---|---|---|
| T0: CLEAN_TT − OLD | −0.007 [−0.052, +0.038] | −0.015 [−0.060, +0.032] | no measurable change |
| T0: CLEAN_ALL − OLD | −0.010 [−0.039, +0.027] | −0.012 [−0.043, +0.028] | no measurable change |
| T2: CLEAN_TT − OLD | −0.003 [−0.030, +0.029] | −0.002 [−0.029, +0.030] | no measurable change |
| T2: CLEAN_ALL − OLD | +0.002 [−0.023, +0.030] | +0.001 [−0.027, +0.032] | no measurable change |
| T0: CLEAN_TT − CLEAN_ALL | +0.003 [−0.032, +0.035] | −0.003 [−0.036, +0.024] | tie |
| T2: CLEAN_TT − CLEAN_ALL | −0.005 [−0.031, +0.020] | −0.002 [−0.030, +0.023] | tie |

- Neither clean build is worse than OLD. They tie with each other on both models.
- **Adopted build: CLEAN_TT**, by the tie rule.
- On the large pairs the contrasts also include 0. The largest is CLEAN_ALL T0 − OLD T0: −0.037 [−0.087, +0.013].
- The CIs are about ±0.03 to ±0.045. An effect smaller than that cannot be seen with 435 pairs.

## Checks (not used for selection)

- **Best-of-n labels instead of the median (T0):** +0.004 [−0.006, +0.014].
  - This is on the 380 pairs whose rows are the same row in both builds. In the other pairs the best lap and the
    median lap come from different rows.
  - The ranking does not depend on how repeated laps are summarised.
- **Second preset seed (T0):** −0.000 [−0.013, +0.013] on 433 pairs. The preset draw does not move the result.
- **Session spread per training fold** (40 fits, CLEAN_ALL):
  - Race 1.24–1.39 %, Quali 1.17–1.25 %, Time Trial 0.59–0.67 %.
  - At most 7.6 % from the median. The weights are stable.

## Each build's own C3 metrics

Critic 3, F_person, on the build's own rows and pairs. These numbers are not comparable across builds, because the
rows, labels and pairs differ.

| Model | Pair accuracy (pairs) | R² gain over nuisance-only | Time Trial R² gain | MAE, % |
|---|---|---|---|---|
| OLD T0 | 0.579 [0.554, 0.606] (2,946) | 0.046 [0.028, 0.062] | 0.081 [0.064, 0.100] | 1.17 |
| OLD T2 | 0.577 [0.551, 0.604] (2,946) | 0.046 [0.027, 0.065] | 0.081 [0.059, 0.103] | 1.17 |
| CLEAN_TT T0 | 0.602 [0.552, 0.659] (435) | 0.051 [0.036, 0.065] | same | 0.90 |
| CLEAN_TT T2 | 0.610 [0.553, 0.677] (435) | 0.049 [0.029, 0.068] | same | 0.90 |
| CLEAN_ALL T0 | 0.572 [0.546, 0.601] (2,397) | 0.023 [0.009, 0.038] | 0.058 [0.042, 0.074] | 1.13 |
| CLEAN_ALL T2 | 0.576 [0.551, 0.603] (2,397) | 0.027 [0.011, 0.044] | 0.063 [0.043, 0.083] | 1.12 |

Barcelona (pre-2023 Spain layout) still carries no information. CLEAN_TT has 25 rows and no pairs. CLEAN_ALL has 65
rows and 3 pairs. The critic-3 R² gain there includes 0 on both (T0: −0.010 [−0.067, +0.041] and −0.027
[−0.099, +0.032]).

Per-session noise is the residual SD after the nuisance-only model on held-out persons:

| Session | OLD | CLEAN_ALL | CLEAN_TT |
|---|---|---|---|
| Race | 1.53 % | 1.51 % | – |
| Quali | 1.58 % | 1.57 % | – |
| Time Trial | 1.37 % | 1.25 % | 1.26 % |

- Race and Quali barely change.
- The Time Trial drop is partly mechanical. A median label is less noisy even when no bias is removed.

## Placebo (shuffled setups)

| Model | Placebo pair accuracy | Placebo R² gain | Bar | Real − placebo | Guard off |
|---|---|---|---|---|---|
| OLD T0 | 0.558 [0.532, 0.586] | 0.0021 [0.0005, 0.0039] | missed | +0.026 [−0.003, +0.054] | 0.510 [0.482, 0.543] |
| OLD T2 | 0.513 [0.486, 0.540] | 0.0022 [−0.0003, 0.0046] | passed | +0.060 [+0.023, +0.097] | 0.510 [0.481, 0.542] |
| CLEAN_TT T0 | 0.589 [0.530, 0.650] | 0.0033 [0.0010, 0.0057] | missed | +0.009 [−0.031, +0.049] | 0.464 [0.412, 0.515] |
| CLEAN_TT T2 | 0.554 [0.502, 0.611] | 0.0022 [−0.0003, 0.0050] | missed | +0.039 [−0.032, +0.121] | 0.526 [0.451, 0.584] |
| CLEAN_ALL T0 | 0.555 [0.530, 0.582] | 0.0029 [0.0016, 0.0042] | missed | +0.009 [−0.013, +0.031] | 0.515 [0.484, 0.542] |
| CLEAN_ALL T2 | 0.524 [0.496, 0.554] | 0.0032 [0.0002, 0.0064] | missed (R² part) | +0.050 [+0.010, +0.092] | 0.495 [0.472, 0.520] |

- The placebo is scored on each build's own pairs.
- With the guard off the placebo is at chance everywhere. The misses come from the guard prior, as in C3 (open
  point 1), not from a leak.
- The CLEAN_TT placebo CIs are about twice as wide as OLD's (only 435 pairs).
- For T0, the real − placebo margin shrinks from +0.026 on OLD to +0.009 on both clean builds. By the review, a
  smaller margin means the setup signal fell, not the noise.
- T2 keeps a clear margin on CLEAN_ALL (+0.050) and OLD (+0.060). On CLEAN_TT it is wide and includes 0.

## TD3 test (floor checks within a build)

Ten half-splits per build, 500 contexts per split. The gain is the lap-time gain by the referees at the freeze
point, in % (positive = faster). These gains are compared only within a build.

| Build | Model | Q1 ascent | Lookup | Random direction | − random | − placebo | Floor |
|---|---|---|---|---|---|---|---|
| CLEAN_TT | T0 | 0.024 [0.020, 0.028] | 0.007 [0.004, 0.011] | −0.009 | +0.033 [+0.030, +0.037] | −0.002 [−0.005, +0.002] | fails |
| CLEAN_TT | T2 | 0.023 [0.019, 0.026] | 0.004 [0.001, 0.008] | −0.009 | +0.032 [+0.029, +0.036] | −0.003 [−0.006, +0.000] | fails |
| CLEAN_TT | placebo | 0.026 [0.023, 0.028] | −0.008 [−0.012, −0.004] | −0.008 | | | |
| CLEAN_ALL | T0 | −0.007 [−0.011, −0.002] | 0.010 [0.006, 0.013] | −0.010 | +0.003 [−0.001, +0.008] | +0.027 [+0.023, +0.031] | fails |
| CLEAN_ALL | T2 | −0.019 [−0.024, −0.014] | 0.004 [0.001, 0.007] | −0.011 | −0.008 [−0.013, −0.004] | +0.015 [+0.010, +0.020] | fails |
| CLEAN_ALL | placebo | −0.034 [−0.038, −0.029] | −0.039 [−0.044, −0.034] | −0.010 | | | |

For comparison, on OLD (C3) T0 gained 0.021 [0.015, 0.026], 0.020 above the placebo, and passed the floor.

What this shows:
- **On CLEAN_TT the ascent gain is not a setup signal.** The placebo critic, trained on shuffled setups, climbs as far
  by the referees. Only the lookup control still separates the real critic from the placebo.
- **On CLEAN_ALL the ascent makes laps slower** by the referees. The real critics hurt less than the placebo, but T0 is
  no better than a random direction.
- **The critics still claim far more than the referees find.** T0 claims 0.48 % on both clean builds.
- **Only the GBT referee qualifies.**
  - On CLEAN_TT it qualifies in 7 of 10 splits; on CLEAN_ALL in 8 of 10.
  - The kNN referee never qualifies on a cleaned build. The primary gain rests on one referee.

## Selection

- **Build:** CLEAN_TT, by the frozen tie rule. Neither clean build is worse than OLD on the common test.
- **Model within CLEAN_TT:** none. Both T0 and T2 miss the placebo bar, as T0 did in C3. Both also fail the TD3
  floor, which the C3 models passed.
- The frozen rule does not cover a chosen build without a floor-passing model. This is left to Ibrahim. The options
  as they stand:
  - keep the C3 critic (OLD T0) as TD3's Q;
  - adopt CLEAN_TT for the critic numbers but keep the C3 critic for TD3;
  - look into why the cleaned builds lose the gradient signal before choosing.

## What the cleaning did

The parent is the C3 build: 21,867 rows from F1 2020, F1 23, F1 24, F1 25 and F1 26. The rules ran in this order.

- **K1, exact duplicates.** Rows that repeat the same person, game, layout, session, setup and lap time. 2 rows removed.
- **K2, repeated laps.** A driver who ran the same setup more than once in one context now gives one row. Its label
  is the median lap of the group, not the best lap. The best lap favours the setup the driver ran most often. 1,563
  rows removed.
- **K3, presets.** 49 setups are shared by 20 or more drivers. A preset row is kept when its driver ran at least two
  different setups on that layout, because then it adds a within-driver comparison. Of the other preset rows, at most
  5 per preset and layout are kept, drawn as whole driver groups with a fixed seed. 2,639 rows removed.
- **K4, sessions.** CLEAN_TT keeps only Time Trial rows. CLEAN_ALL keeps all sessions and gives Race and Quali rows a
  lower weight in training.
- The C3 filters ran again after K1–K3, and the labels were computed again. The robust z filter removed 29 rows in
  CLEAN_TT and 40 in CLEAN_ALL. The hard cut (lap no faster than 0.92 of the real pole) removed none.

Rows per rule and game:

| Step | F1 2020 | F1 23 | F1 24 | F1 25 | F1 26 | Total |
|---|---|---|---|---|---|---|
| C3 build | 1,192 | 272 | 205 | 12,184 | 8,014 | 21,867 |
| after K1 | 1,192 | 272 | 205 | 12,183 | 8,013 | 21,865 |
| after K2 | 1,095 | 272 | 205 | 11,335 | 7,395 | 20,302 |
| after K3 | 931 | 272 | 205 | 9,976 | 6,279 | 17,663 |
| CLEAN_TT | 276 | 272 | 205 | 3,116 | 1,651 | 5,520 |
| CLEAN_ALL | 921 | 272 | 205 | 9,955 | 6,270 | 17,623 |

Examples (no ids):
- K2: one F1 2020 Austria Quali group had laps of 65.619, 65.664 and 65.956 s. The label is now 65.664 s, not 65.619 s.
- K3: one F1 26 preset was run by 180 drivers in 497 rows on 14 layouts. 132 rows are left.

### Rule checks (true by construction, not evidence)

| Check | C3 build | CLEAN_TT | CLEAN_ALL |
|---|---|---|---|
| exact duplicate rows | 2 | 0 | 0 |
| repeated (driver, setup, context) rows | 1,565 | 0 | 0 |
| rows outside the knob box, missing knobs or laps | 0 | 0 | 0 |

### Before and after

| Measure | C3 build | CLEAN_TT | CLEAN_ALL |
|---|---|---|---|
| rows | 21,867 | 5,520 | 17,623 |
| persons | 2,939 | 1,527 | 2,556 |
| preset share of rows | 22.5 % | 11.3 % | 10.5 % |
| most rows of one setup on one layout | 107 | 17 | 36 |
| 99th percentile of that count | 25 | 10 | 15 |
| same-context pairs, all sessions | 2,946 | 435 | 2,397 |
| same-context pairs, Time Trial | 557 | 435 | 435 |
| Barcelona-layout rows | 91 | 25 | 65 |
| Barcelona-layout pairs | 3 | 0 | 3 |

Time Trial pairs per game:

| Game | C3 build | after cleaning |
|---|---|---|
| F1 2020 | 8 | 8 |
| F1 23 | 0 | 0 |
| F1 24 | 0 | 0 |
| F1 25 | 344 | 277 |
| F1 26 | 205 | 150 |

- F1 2020 has only 8 Time Trial pairs. Its per-game pair accuracy is noise.
- F1 23 and F1 24 have no pairs at all. They add rows and context, not ranking evidence.

Share of pairs lost per game:

| Game | all sessions | Time Trial |
|---|---|---|
| F1 2020 | 12 % | 0 % |
| F1 25 | 15 % | 19 % |
| F1 26 | 27 % | 27 % |

The label SD fell from 1.60 % to 1.28 % (CLEAN_TT) and 1.54 % (CLEAN_ALL). This is not quality evidence. A median of
several laps has a lower spread even when no bias is removed.

### Session noise and weights

Before K2, repeated laps of one setup show how noisy each session is. The pooled spread inside a group is 1.34 % in
Race, 1.21 % in Quali and 0.63 % in Time Trial. Race and Quali laps carry fuel and tyre state the data does not record.

The weight of a session is (Time Trial spread / session spread)², clipped to [0.1, 1]. It is estimated inside each
training fold from that fold's rows only. On all persons it gives Time Trial 1, Quali 0.27 and Race 0.22. The audit's
rough values were 1, 0.34 and 0.30.

After K2 there are no repeats left, so this spread cannot be measured on the cleaned data. Per-session noise after
cleaning is reported below as the residual SD after the nuisance-only model on held-out persons.

### Who lost data

Cleaning removes most of the data of some persons. This changes the person mix of the test.

| | CLEAN_TT | CLEAN_ALL |
|---|---|---|
| persons left | 1,527 of 2,939 | 2,556 of 2,939 |
| persons removed entirely | 1,412 | 383 |
| persons who lost more than half their rows | 1,912 | 517 |
| median share of a person's rows removed | 93 % | 0 % |
| share of all removed rows held by the 5 persons who lost most | 5.1 % | 8.3 % |

In CLEAN_TT most of the loss is the Race and Quali rows, by design.

### What C4 does not clean

- Setups copied by 2 to 19 drivers. Only the 49 setups with 20 or more drivers count as presets.
- Assists. They stay in, as decided.
- Fuel and tyre state in Race and Quali. These rows are only down-weighted.
- Identical lap times of different drivers. In one game, layout and session, 418 pairs of different drivers have the
  same lap to the millisecond. Chance alone predicts about 405, from how densely the laps lie within 10 ms. The
  count fits chance collisions.
- 33 exact telemetry laps were not the median lap of their group. They were not given back to the group.
