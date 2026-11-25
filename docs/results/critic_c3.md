# C3 results: setup critic trials on all F1 game data

Stage C3, 22 Nov 2026. Spec: C3_critic_trials.md with C3_review.md and C3_review_td3.md. Runs are gitignored.

Data:
- One build with 21,867 rows (round E). This covers F1 2020, F1 23, F1 24, F1 25 and F1 26.
- Round T is its 1,172 telemetry rows.
- Barcelona target: the pre-2023 Spain layout. It has 91 rows in round E and 6 in round T. All Spain rows number 1,090.

Conventions (as in C2):
- Pair accuracy is the share of same-context setup pairs ranked in the right order by the setup part of the critic. 0.5 is chance.
- R² gain is the gain over the nuisance-only model.
- MAE is in % lap time.
- CIs are 95 %, from a person-cluster bootstrap with 2,000 draws.
- TD3-test gains are in % lap time. Positive means faster.
- Only the comparisons named in C3-R10 items 2–5 are confirmatory. Every other difference is descriptive.

## Summary

- **Selection:**
  - The test is informative.
  - Two candidates are eligible and pass the floor: T0|E and T2|E.
  - **Winner: T0|E**, critic 1 at rung 2 (level L1), 1,012 parameters.
  - TD3's Q stays the C2-procedure critic on all round-E data.
  - No new architecture beat it.
- **Gain is tiny, and the critic overclaims it about 26 times.**
  - Following T0|E's Q1 for the distance budget gains **0.021 % [0.015, 0.026]** lap time by the referees.
  - The critic itself claims **0.53 %** at the same points.
- **Q1 ascent does not beat the lookup control** for T0|E.
  - The lookup control picks the best real setup of the context by the critic.
  - Q1 ascent: 0.0206 % [0.0153, 0.0262]. Lookup: 0.0223 % [0.0163, 0.0288].
- **The only number above the lookup** is T2|E's q_min ascent: 0.0290 % [0.0233, 0.0353].
  - It is secondary, not pre-registered for selection, and was not acted on.
- **Two placebo bars are missed (C3-R17):** T0|E and the T3 round-E placebo.
  - QA traced the T0|E miss to the shape of the off-support guard, not to a label leak. With the guard off, the placebo falls to 0.510.
  - Per the rule this is reported and not tuned. It is the first open point for Ibrahim.
- **Critic 2 stays a negative result.** T3 does not beat C2 critic 2 or nuisance-only in either round.
- Smoothing is not adopted. The ensemble add-on does not help.

## Bars: judged

| Bar | Value | Result |
|---|---|---|
| R10.2 eligibility (F_person r1–r2, e = 0, round-E pairs, vs T0\|E; CI low > −0.02) | T2\|E +0.002 [−0.013, 0.017]; T1\|E −0.008 [−0.028, 0.010]; T0\|T −0.025 [−0.058, 0.005]; T1\|T −0.041 [−0.071, −0.012]; T2\|T −0.026 [−0.057, 0.003] | eligible: T0\|E, T2\|E |
| R10.2 for the four TD3 reference points (round E) | code ReLU −0.008 [−0.027, 0.009]; code SiLU+LN −0.016 [−0.037, 0.004]; paper ReLU −0.013 [−0.029, 0.001]; paper SiLU+LN −0.012 [−0.029, 0.003] | none eligible |
| R9.7 floor (beats random direction and placebo, paired CI low > 0) | every candidate except T3\|E and T3\|T | T3 fails both rounds |
| R10.3 winner | T0\|E 0.0206 vs T2\|E 0.0166 (T2 − T0 −0.0039 [−0.0083, 0.0003], a tie) | T0\|E: best point and smaller |
| R10.5 T3 replaces critic 2 | fails on F_person and F_cell in both rounds | critic 2 stays negative |
| C3-T5.3 smoothing | on − off −0.0052 [−0.0091, −0.0014] | not adopted |
| R17 placebo, round E (pair CI includes 0.5) | T0 0.558 [0.532, 0.586]; T1 0.516 [0.488, 0.544]; T2 0.513 [0.486, 0.540]; T3 0.531 [0.506, 0.555] | **T0 and T3 miss** |
| R17 placebo, R² gain CI includes 0 or lies below | T0\|E +0.0021 [0.0005, 0.0039]; others include 0 or lie below | **T0\|E misses** |

## Barcelona (pre-2023 Spain layout)

- 91 rows in round E, but only **3** same-context pairs. Pair accuracy there is 0.67 [0, 1] for nearly every model. It carries no information.
- R² gain of critic 3 on these rows:

  | Model | F_person | F_cell |
  |---|---|---|
  | T0\|E | +0.012 [−0.109, 0.112] | +0.014 [−0.036, 0.054] |
  | T1\|E | −0.020 [−0.136, 0.081] | +0.020 [−0.029, 0.059] |
  | T2\|E | −0.013 [−0.152, 0.098] | +0.011 [−0.046, 0.055] |
  | REF points | −0.003 to +0.008, CIs about ±0.09 | not run |

- Every CI spans 0.
- The Barcelona head changes nothing measurable (head − pooled = 0 on 3 pairs).
- Critic 1 − critic 3 ΔR² on the 6 exact Barcelona rows:
  - F_cell −0.13 [−0.72, 0.01];
  - F_person +0.04 [−0.39, 0.59];
  - n = 6, so descriptive only.
- Only the matching layout is reported. A separate all-Spain table was not produced.

## C2 metric set per trial and round (critic 3, pooled)

### Rows and folds

- Round-E models are trained on all rows; round-T models on the 1,172 telemetry rows.
- Every model is scored on all round-E rows of its held-out fold.
- Round-T models therefore predict mostly rows outside their own round. Their pooled R² is negative for that reason.
- The fair cross-round comparison is the common-rows table below.

| Trial\|round | size (params) | R² F_cell | R² F_person | R² F_hash | pair F_cell | pair F_person | pair F_person r1–r2 |
|---|---|---|---|---|---|---|---|
| T0\|E | C2 heads (1,012) | 0.017 [0.013, 0.022] | 0.046 [0.028, 0.062] | 0.020 [0.014, 0.026] | 0.579 [0.553, 0.606] | 0.579 [0.554, 0.606] | 0.576 [0.551, 0.603] |
| T1\|E | fused w16 d1 (433) | 0.016 [0.012, 0.021] | 0.039 [0.024, 0.054] | 0.018 [0.013, 0.024] | 0.570 [0.548, 0.593] | 0.565 [0.544, 0.587] | 0.568 [0.547, 0.590] |
| T2\|E | heads w32 d1 (2,020) | 0.018 [0.013, 0.024] | 0.046 [0.027, 0.065] | 0.017 [0.013, 0.022] | 0.568 [0.542, 0.596] | 0.576 [0.551, 0.604] | 0.579 [0.552, 0.607] |
| T3\|E (style off) | w64 d3 (15,296) | 0.014 [0.010, 0.019] | 0.036 [0.024, 0.049] | 0.013 [0.009, 0.019] | 0.572 [0.551, 0.594] | 0.564 [0.541, 0.588] | – |
| REF code ReLU \|E | 256-256 (72,705) | – | 0.037 [0.023, 0.050] | – | – | 0.568 [0.546, 0.591] | 0.568 |
| REF code SiLU+LN \|E | 256-256 (72,705) | – | 0.036 [0.022, 0.049] | – | – | 0.560 [0.534, 0.585] | 0.560 |
| REF paper ReLU \|E | 400-300 (135,501) | – | 0.037 [0.025, 0.050] | – | – | 0.563 [0.541, 0.588] | 0.563 |
| REF paper SiLU+LN \|E | 400-300 (135,501) | – | 0.035 [0.020, 0.048] | – | – | 0.564 [0.542, 0.589] | 0.564 |
| T0\|T | C2 heads (1,012) | −0.119 | −0.117 | −0.124 | 0.556 [0.531, 0.583] | 0.551 [0.524, 0.581] | 0.551 [0.523, 0.580] |
| T1\|T | fused w256 d2 (72,705) | −0.088 | −0.097 | −0.091 | 0.542 [0.520, 0.563] | 0.538 [0.517, 0.562] | 0.535 [0.514, 0.558] |
| T2\|T | heads w16 d1 (1,012) | −0.110 | −0.109 | −0.111 | 0.562 [0.541, 0.585] | 0.551 [0.528, 0.575] | 0.550 [0.525, 0.576] |
| T3\|T (style off) | w64 d3 (15,296) | −0.112 | −0.110 | −0.105 | 0.516 [0.496, 0.536] | 0.510 [0.495, 0.525] | – |

Pair counts and other notes:
- 2,946 pairs over 281 persons.
- The REF points ran on F_person r1–r2 only (C3-T4.3). Their "pair F_person" column is therefore the r1–r2 value.
- Paired, descriptive, vs T0|E (F_person R²): every REF point is lower by about 0.009–0.011, with CIs excluding 0.

Per game (T0|E, F_person, R² / pair accuracy):
- F1 25: 0.049 / 0.570.
- F1 26: 0.038 / 0.597.
- F1 2020: 0.063 / 0.544 (65 pairs).
- F1 23 and F1 24: R² −0.010 and +0.049; no pairs.
- The other trials follow the same pattern.

### Common test rows (the 1,172 held-out round-T telemetry rows)

| Model | R² F_person | MAE F_person | R² F_cell | MAE F_cell |
|---|---|---|---|---|
| T0\|E | 0.136 [0.096, 0.170] | 1.189 | 0.045 | 0.730 |
| T1\|E | 0.123 [0.086, 0.155] | 1.201 | 0.043 | 0.731 |
| T2\|E | 0.145 [0.097, 0.185] | 1.185 | 0.050 | 0.727 |
| T0\|T | −0.006 [−0.013, 0.001] | 0.511 | −0.003 | 0.429 |
| T1\|T | 0.011 [−0.009, 0.029] | 0.511 | 0.002 | 0.435 |
| T2\|T | 0.005 [−0.015, 0.033] | 0.510 | −0.010 | 0.434 |

- Each R² gain is over its own round's nuisance model, so R² is not comparable across rounds.
- The MAE is comparable.
- Round-T models have the lower MAE on these rows (0.51 vs 1.19 % on F_person). Their nuisance fits the telemetry rows' own groups.
- Round-T setup parts add nothing over their nuisance.

### Critic 1 (style) vs critic 3, the B23 ladder, critic 2

| Trial\|round | ΔR² c1 − c3 F_cell | ΔR² F_person | ladder: delivered rung | style shuffle (mean real − shuffled R², F_person) |
|---|---|---|---|---|
| T0\|E | +0.020 [−0.004, 0.040] | +0.021 [−0.027, 0.064] | rung 2 (L1 25, L2 3, L3 2 of 30 fold jobs); rung 0 fails on F_person | +0.030 |
| T1\|E | −0.003 [−0.018, 0.011] | +0.010 [−0.004, 0.026] | rung 0 | +0.013 |
| T2\|E | −0.004 [−0.034, 0.022] | +0.014 [−0.018, 0.045] | rung 2 | +0.014 |
| T0\|T | +0.006 [−0.005, 0.015] | +0.023 [0.009, 0.037] | rung 0 | +0.020 |
| T1\|T | +0.008 [−0.004, 0.020] | +0.020 [0.005, 0.036] | rung 0 | +0.018 |
| T2\|T | +0.012 [0.005, 0.019] | +0.013 [0.004, 0.022] | rung 0 | +0.013 |
| REF (E) | not run | −0.021 to +0.004 | pending (needs F_cell; TD3 test used rung 0) | not run |

- Critic 1 at e = 0 equals critic 3 on pairs in every trial: difference 0.000, by construction.
- C2 critic 2 (T0 run) minus nuisance-only, MAE on the telemetry rows:
  - F_cell +0.006 [−0.005, 0.017];
  - F_person −0.003 [−0.022, 0.016].
  - It is still not better than nuisance-only.

## Capacity sweep and the line (F_person r0 = selection set)

Rule (C3-R7.3):
- The primary condition is held-out R² gain.
- Round E adds a co-condition: pair accuracy within one paired SE of its best.
- The selected size is the smallest one within one paired SE of the best on both conditions.

Held-out R² gain vs size (parameters, LayerNorm affine excluded):

| Size | T1\|E | T1\|T | T2\|E | T2\|T |
|---|---|---|---|---|
| w16 d1 | **0.043** (433) | 0.004 | 0.040 (1,012) | **0.018** (1,012) |
| w32 d1 | 0.042 (865) | 0.011 | **0.044** (2,020) | 0.007 |
| w64 d1 | 0.037 | 0.015 | 0.045 (4,036) | 0.003 |
| w128 d1 | 0.038 | 0.027 | 0.040 | −0.006 |
| w256 d1 | 0.037 | 0.021 | 0.041 | 0.011 |
| w16 d2 | 0.038 | 0.000 | 0.037 | −0.016 |
| w64 d2 | 0.036 | 0.015 | 0.032 | 0.012 |
| w128 d2 | 0.033 | 0.015 | 0.038 | 0.041 |
| w256 d2 | 0.028 | **0.067** (72,705) | 0.034 | −0.016 |
| w64 d3 | 0.025 | −0.035 | 0.031 | 0.008 |
| w256 d3 | 0.036 | 0.050 | 0.032 | 0.009 |

Bold marks the selected size. Reading:

- **Round E:**
  - R² is flat at 0.025–0.045 from 433 to 540k parameters.
  - Every CI is about ±0.017 wide, so no size is better.
  - The smallest sizes win under the rule.
  - Train R² gain stays at 0.015–0.025. The held-out curve does not drop.
  - The TD3-relevant sign is the gradient off support. Mean ‖∂q/∂p‖ on support-box points rises with depth: T1 1.0 at d1 vs 1.4–1.5 at w128–256 d3. On training rows it does not rise.
- **Round T:**
  - Most CIs span 0; for example, T1|T w256 d2 is 0.067 [0.000, 0.134].
  - The chosen sizes (T1 w256 d2, T2 w16 d1) are noise-level choices.
- **LayerNorm off, at the selected sizes (C3-R7.1), held-out R² / pair:**
  - T1|E w16 d1: 0.044 / 0.576, vs 0.043 / 0.560 with LayerNorm.
  - T2|E w32 d1: 0.043 / 0.577, vs 0.044 / 0.568.
  - Round T without LayerNorm: −0.003 to −0.010.
  - No consistent effect.
- **T3 (trunk on round T):**
  - Selected w64 d3 (15,296), 0.075 [0.008, 0.136]. It was the only size within one SE.
  - All other sizes span 0 (−0.016 to 0.048). This is a noisy pick.

## T3: segment-response critic vs the segment prior

- **Lap accuracy (critic-2 role, R10.5), on the round-T held-out telemetry rows, style-on T3 minus C2 critic 2 (MAE):**
  - Round E: F_person +0.0065 [−0.0039, 0.0174]; F_cell +0.0016 [−0.0057, 0.0092].
  - Round T: F_person −0.0023 [−0.0125, 0.0082]; F_cell +0.0035 [−0.0024, 0.0097].
  - Against nuisance-only, every CI includes 0.
  - **R10.5 fails in both rounds.**
- **Style-off T3** on the same rows:
  - Round E: +0.73 % MAE (F_person) and +0.31 % (F_cell) worse than nuisance.
  - Round T: +0.007 to +0.008.
  - On round E the style-off lap sum is far off on the telemetry rows.
- **Responses (style-off, F_person, round E), held-out MAE vs the segment prior:**
  - Segment time is worse than the prior: 0.0343 vs 0.0322, R² vs prior −0.038 [−0.058, −0.020].
  - Speeds (mean, min, max) are 1–2 % better: R² vs prior 0.001–0.002, CIs above 0.
  - Throttle, brake and |steer| are at the prior (R² 0.000).
  - Round T: segment time is worse (R² −0.136), and everything else is exactly at the prior.
  - **The segment critic has not learnt per-segment setup responses.**

Ablations (F_person r0):

| Variant | Round E pair | Round E R² | Round T pair | Round T R² | main − variant MAE, telemetry rows |
|---|---|---|---|---|---|
| main (aux on) | 0.564 | 0.036 | 0.510 | −0.110 | – |
| aux off | 0.572 [0.547, 0.598] | 0.034 | 0.522 | −0.113 | E **+0.0139 [0.0032, 0.0244]**; T −0.0005 [−0.0022, 0.0010] |
| track only (no p, no style) | 0.500 | 0.000 | 0.500 | −0.122 | E −0.059 [−0.075, −0.041]; T −0.003 |
| shuffled-setup placebo | 0.531 [0.506, 0.555] | −0.001 | 0.519 [0.495, 0.541] | −0.116 | E −0.065; T −0.003 |
| setup only (C2 critic 2) | see R10.5 above | | | | |

- On round E, aux-off is better than aux-on on lap MAE, and the CI excludes 0.
- The pre-registered rule (C3-R8.7) then says:
  - switch the delivered T3 to aux-off;
  - run the gradient-cosine variant.
- **Neither was done** (deviation D-T3 below). The delivered T3 bundle is aux-on.
- Because R10.5 fails and T3 is not TD3's Q, no selection depends on it. Whether aux-off would pass R10.5 was not evaluated.

## TD3 test (10 person-split runs, 500 contexts each, Q1 ascent, distance budget)

### Referees

- Referees qualify per run when their held-out pair-accuracy CI low is > 0.5 (C3-R9.3).
- Gradient-boosted trees qualify in 6 of 10 runs; pair accuracy 0.50–0.58.
- kNN qualifies in 3 of 10 runs; pair accuracy 0.50–0.54.
- Runs 0, 5 and 9 have no qualifying referee. They do not enter the primary.
- The T0 ensemble referee is reported and used only for the cosine. Its pair accuracy is 0.56–0.61.
- The test is informative, but the referees are weak. A 0.02 % gain is close to what they can resolve.

### Results

All values are % lap time. The primary is the mean of the qualifying referees at freeze. The floor is vs random and vs placebo.

| Candidate | params | **primary (Q1)** | q_min | lookup | random | vs random | vs placebo | claimed | claimed − referee | cos with T0 ensemble | floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **T0\|E (winner)** | 1,012 | **0.0206 [0.0153, 0.0262]** | 0.0222 [0.0171, 0.0279] | 0.0223 [0.0163, 0.0288] | −0.0081 | 0.0286 [0.0238, 0.0342] | 0.0199 [0.0156, 0.0246] | 0.533 | 0.520 | 0.83 | pass |
| T2\|E | 2,020 | 0.0166 [0.0116, 0.0219] | **0.0290 [0.0233, 0.0353]** | 0.0223 [0.0161, 0.0291] | −0.0076 | 0.0242 | 0.0160 | 0.468 | 0.459 | 0.57 | pass |
| T1\|E | 433 | 0.0146 [0.0092, 0.0201] | 0.0122 | 0.0140 | −0.0102 | 0.0248 | 0.0139 | 0.505 | 0.499 | 0.53 | pass |
| T3\|E | 15,296 | 0.0044 [−0.0006, 0.0094] | 0.0056 | 0.0093 | −0.0080 | 0.0125 | 0.0038 [−0.0022, 0.0098] | 0.497 | 0.494 | 0.54 | **fail** |
| T0\|T | 1,012 | 0.0096 [0.0050, 0.0143] | 0.0107 | 0.0002 | −0.0069 | 0.0165 | 0.0090 | 0.099 | 0.098 | 0.65 | pass |
| T1\|T | 72,705 | 0.0092 [0.0036, 0.0147] | 0.0048 | −0.0052 | −0.0098 | 0.0190 | 0.0086 | 0.267 | 0.270 | 0.68 | pass |
| T2\|T | 1,012 | 0.0192 [0.0139, 0.0245] | 0.0114 | −0.0072 | −0.0078 | 0.0270 | 0.0186 | 0.095 | 0.091 | 0.69 | pass |
| T3\|T | 15,296 | −0.0042 [−0.0087, −0.0001] | −0.0041 | −0.0295 | −0.0079 | 0.0037 [−0.0006, 0.0077] | −0.0049 | 0.506 | 0.514 | 0.11 | **fail** |
| REF paper SiLU+LN | 135,501 | 0.0216 [0.0157, 0.0277] | 0.0206 | 0.0159 | −0.0090 | 0.0307 | 0.0210 | 0.481 | 0.470 | 0.63 | pass (not eligible) |
| REF paper ReLU | 135,501 | 0.0195 [0.0137, 0.0251] | 0.0225 | 0.0168 | −0.0095 | 0.0290 | 0.0189 | 0.483 | 0.475 | 0.68 | pass (not eligible) |
| REF code ReLU | 72,705 | 0.0125 [0.0071, 0.0180] | 0.0161 | 0.0120 | −0.0098 | 0.0223 | 0.0119 | 0.626 | 0.619 | 0.64 | pass (not eligible) |
| REF code SiLU+LN | 72,705 | 0.0124 [0.0071, 0.0181] | 0.0206 | 0.0129 | −0.0092 | 0.0216 | 0.0118 | 0.446 | 0.438 | 0.51 | pass (not eligible) |
| placebo (T0 critic 3, permuted p) | 1,012 | 0.0006 [−0.0047, 0.0063] | −0.0037 | −0.0164 | −0.0067 | – | – | 0.296 | 0.304 | 0.71 | reference |
| T0 bootstrap twins | 1,012 | 0.0186 [0.0136, 0.0238] | 0.0212 | 0.0074 | −0.0067 | – | – | 0.369 | 0.360 | 0.79 | reference |
| T0\|E + smoothing | 1,012 | 0.0154 [0.0111, 0.0198] | 0.0167 | 0.0068 | −0.0070 | 0.0224 | 0.0147 | 0.248 | 0.236 | 0.78 | pass |

Paired vs T0|E (primary, descriptive except R10.3):

| Candidate | Difference |
|---|---|
| REF paper SiLU+LN | +0.0011 [−0.0033, 0.0056] (tie) |
| REF paper ReLU | −0.0011 [−0.0057, 0.0036] |
| T0 bootstrap twins | −0.0020 [−0.0060, 0.0020] |
| T2\|T | −0.0014 [−0.0061, 0.0035] |
| T2\|E | −0.0039 [−0.0083, 0.0003] |
| T1\|E | −0.0060 [−0.0106, −0.0014] |
| both REF code points | −0.008 |
| T0\|T | −0.011 |
| T1\|T | −0.011 |
| T3\|E | −0.016 |
| T3\|T | −0.025 |

Other per-candidate quantities:
- Steps to freeze, mean per context: 14–45.
- Share of knobs at ±1 at freeze: 0.07–0.20 (T0|E 0.20).
- Share of freeze points whose nearest real setup is an older-game row: 0.32–0.38.

What the table says:
- **Claimed vs real:**
  - Every NN critic claims 0.1–0.6 % for a move that the referees score at 0.00–0.02 %.
  - For the winner, the claim is about 26 times the referee gain.
  - The critic's absolute q differences between setups cannot be used as lap-time predictions.
  - Only the direction is (weakly) right.
- **Lookup vs ascent:**
  - For T0|E the Q1 ascent (0.0206) is not above the lookup control (0.0223).
  - A TD3 actor following T0|E's gradient would, on this evidence, do no better than picking the best existing setup by the same critic.
  - The q_min ascent of T2|E (0.0290) is the only number above the lookup. It is reported, not acted on.
- **Round T** critics have small claims (0.1–0.3 %) and lookups at or below 0. Their own ranking of real setups does not transfer to the referees.
- **ReLU vs SiLU+LN (REF points):** paper ReLU 0.0195 vs paper SiLU+LN 0.0216, code ReLU 0.0125 vs code SiLU+LN 0.0124. No activation effect.

### Smoothing (C3-T5)

- Noise in training lowers the claim from 0.53 to 0.25 %.
- It also lowers the referee gain: on − off −0.0052 [−0.0091, −0.0014].
- Not adopted.
- **Caveat (QA M2):** in this run the smoothing variant's seeds were keyed by its own name. It therefore got a different init, batch order and guard draws from T0|E, while C3-T5.2 asks for identical seeds.
  - The −0.0052 mixes the smoothing effect with init noise.
  - "Not adopted" stands, because off is the default and on did not improve.
  - "Smoothing hurts" is not a clean reading.
  - Fixed for future runs: '+smooth' now shares every seed with its base candidate.

### Ensemble add-on (R9.9, report only; T0|E, 5 person-bootstrap members, ascent on mean − k·std of Q1)

| k | primary | GBT gain | kNN gain | claimed | steps |
|---|---|---|---|---|---|
| 0 | 0.0128 [0.0076, 0.0182] | 0.0077 | 0.0056 | 0.432 | 18.6 |
| 0.5 | 0.0152 [0.0098, 0.0207] | 0.0079 | 0.0061 | 0.388 | 18.6 |
| 1 | 0.0160 [0.0107, 0.0215] | 0.0083 | 0.0040 | 0.354 | 18.8 |
| 2 | −0.0095 [−0.0140, −0.0046] | −0.0121 | 0.0022 | 0.347 | 33.3 |

- Every k is below the single T0|E (0.0206).
- At k = 2 the ascent wanders: 33 steps, and a negative gain.
- The ensemble does not help on this test.

## Selection (C3-R10, rule as written to the bars before training)

Steps:
1. Every trial's critic 1 goes through the B23 ladder.
2. Eligible: F_person pair accuracy at e = 0, round-E pairs, r1–r2, non-inferior to T0|E (paired CI low > −0.02).
3. Winner: the best Q1-ascent primary among eligible candidates that pass the floor.
4. Ties (CI of the difference includes 0) go to the smaller parameter count, then T0 > T1 > T2 > T3, then the activation default.
   - The default is ReLU (Ibrahim, spec 0d.2). It was SiLU+LN in the config during the runs.
   - No tie needed it.

Outcome:
- **Pool: T0|E, T2|E. Winner T0|E**, with the higher point (0.0206 vs 0.0166) and the smaller size (1,012 vs 2,020).
- T3 is not in the pool (R10.4).

REF points:
- In the first report run, the REF points showed rung "pending" with no eligibility.
  - Their ladder needs F_cell, and REF ran F_person only (C3-T4.3).
  - Their R10.2 numbers exist on all three rungs and are identical at e = 0.
  - The report now uses the rung the TD3 test used (rung 0).
- This is sound because QA verified that the e = 0 pair accuracy is identical across rungs.
- All four REF points are ineligible. The winner does not change.
- Even if eligible, paper SiLU+LN ties T0|E (+0.0011 [−0.0033, 0.0056]) with 134 times the parameters, so T0|E would stay.
- Changes to the report (QA M1, m2):
  - A floor-passing candidate without an R10.2 result now stops the report instead of dropping out silently.
  - A missing parameter count can no longer win a tie.
  - The report was re-run on the stored ascents, with no refits. Its output is identical: pool T0|E, T2|E; winner T0|E.
- The frozen bars of the runs still say "activation tie -> SiLU+LN". Spec 0d.2 (ReLU) supersedes that clause. A resume now accepts a difference in that clause only.

## Twins, groups and the query game

- **TD3 twins vs bootstrap twins (T0|E, F_person r0):**
  - Pair accuracy: 0.584 vs 0.573, difference +0.011 [−0.004, 0.027].
  - |Q1 − Q2| on training rows: 0.099 vs 0.155.
  - |Q1 − Q2| on support-box points: 0.143 vs 0.305.
  - In the TD3 test the bootstrap twins tie (−0.0020 [−0.0060, 0.0020]).
- **R11 groups (round E, F_person r0, 1 twin), centred PCA vs C2 uncentred:**
  - Pair accuracy: 0.579 vs 0.574, difference +0.005 [−0.007, 0.016].
  - R² difference: +0.0027 [−0.0006, 0.0072].
  - ARI between the partitions: 0.39–0.51 per fold.
  - Centred groups kept, as specified.
- **Query game (R16):**
  - Rank correlation of critic-3 setup scores between query games:
    - Barcelona, uniform vs F1 2020: 0.90;
    - uniform vs each other game: 0.92–0.97;
    - between single games: 0.74–0.95.
  - Delivered: uniform (spec 0d.1).
  - The TD3 test used each context's own game (R9.5).
  - A separate F1 2020 query-game TD3/Barcelona table (0b.3) was not produced; 0d.1 superseded it.

## Placebo (C3-R17): two misses, reported and not tuned

Placebo: critic 3 trained on p permuted within (game, layout), scored on the real test p, F_person r0.
- Bars in round E: pair-accuracy CI includes 0.5, and the R² gain CI includes 0 or lies below it.
- Bar in round T: the R² bar only. Round T has no pair bar (C3_review), but the pair accuracy is shown.

| Trial\|round | real pair (r0) | placebo pair | real − placebo | placebo R² gain | pair bar | R² bar |
|---|---|---|---|---|---|---|
| T0\|E | 0.584 [0.558, 0.612] | **0.558 [0.532, 0.586]** | 0.026 | **+0.0021 [0.0005, 0.0039]** | **miss** | **miss** |
| T1\|E | 0.559 [0.536, 0.583] | 0.516 [0.488, 0.544] | 0.043 | +0.0009 [−0.0023, 0.0040] | pass | pass |
| T2\|E | 0.572 [0.545, 0.600] | 0.513 [0.486, 0.540] | 0.059 | +0.0022 [−0.0003, 0.0046] | pass | pass |
| T3\|E | 0.564 (all repeats) | **0.531 [0.506, 0.555]** | about 0.033 | −0.0012 [−0.0046, 0.0023] | **miss** | pass |
| T0\|T | 0.551 [0.524, 0.581] | 0.566 [0.538, 0.595] | −0.015 | −0.110 [−0.128, −0.092] | (no bar) | pass |
| T1\|T | 0.544 [0.515, 0.574] | 0.543 [0.515, 0.573] | 0.001 | −0.094 [−0.112, −0.075] | (no bar) | pass |
| T2\|T | 0.553 [0.527, 0.582] | 0.545 [0.517, 0.575] | 0.008 | −0.112 [−0.129, −0.096] | (no bar) | pass |
| T3\|T | 0.510 (all repeats) | 0.519 [0.495, 0.541] | about −0.009 | −0.116 [−0.132, −0.101] | (no bar) | pass |

Diagnosis (QA, verified by refitting the five T0|E placebo folds outside the run; no run was changed):
- Two other permutation seeds give 0.565 and 0.561. It is not a seed accident.
- The same fits with the off-support guard switched off give **0.510 [0.482, 0.543]**, which is chance.
- 4 of 5 placebo folds stop at epoch 1–2. The placebo's J is mostly the guard's shape.
- So this is not a label leak. The guard alone ranks within-context pairs at about 0.56.
- About 70 % of T0|E's above-chance pair accuracy (0.584) is reproduced by a guard-only, setup-blind critic.

What it means:
- R10.2 eligibility and every pair-accuracy comparison against T0 measure "setup signal + guard prior".
- A trial with a weaker guard imprint is penalised against T0 for something that is not setup knowledge. Example: T1, placebo 0.516.
- **In the TD3 test, T0|E's gradient does beat the placebo critic:**
  - vs placebo +0.0199 % [0.0156, 0.0246];
  - the placebo's own primary is 0.0006 [−0.0047, 0.0063].
  - The ascent signal is therefore not the guard's.
- Also checked, a smaller and secondary point: the code permutes rows, while R17's wording is "across setup ids".
  - Under a row permutation, 4.3–4.7 % of training rows keep their own p in round E, and 15–19 % in round T. The cause is setups shared by many rows (8,618 distinct setups in 21,867 rows).
  - With the guard off, the placebo is already at chance, so this is not what drives the miss.

## Delivered bundles (TD3 critic interface)

- All bundles are trained on every round-E row (21,867; 1,172 exact rows for the style fine-tune).
- Each loads behind `forward(state, action) -> (q1, q2)`.
- The hard rule holds: 15 knobs in KNOB_ORDER, every mean |∂Q1/∂p_k| finite and above 0, on 256 training rows and 256 support-box points.

| Bundle | Role | min over knobs of mean \|∂Q1/∂p\| (train / box) | sha256 |
|---|---|---|---|
| T0_E_critic1 (rung 2, level L1) | **td3_q** | 0.106 / 0.135 | ea2827e4af1d3c4a179c58ff5ea32fe19328f58294866528baf9c844b4548ffc |
| T0_E_critic3 | style_free_reference | 0.102 / 0.148 | 6a9796a69b8326f63f8abc8fef8dabcb602742c73154bed1c556d77300722073 |
| T3_E_t3_style_on (aux on) | critic2_candidate (not TD3's Q) | 0.152 / 0.081 | e3e9e4abdbee7afe04d5295ce10248be234051f1b24bbe3fe1156e9e0c83ab90 |
| T3_E_t3_style_off (aux on) | critic2_candidate | 0.110 / 0.066 | 2546ef3ca8bff685cebe980b158529b13d9daaac231a6eb358ffd254f53ffd7f |

- Load check at Barcelona: uniform g is 0.2 per game, and the hard-rule minimum is 0.113.

## Provenance

Every run records:
- its code digest (sha256 over its code file list);
- the git state of this repo and of ocd_first_lap;
- the sha256 of every rlsetup source file;
- ocd_lap's code_version.

ocd_first_lap is at 3945634, clean, code_version 70c48ed08c49, for every run.

Three runs started from an uncommitted tree on top of 11ad955: the data build, T0 and T3. The capacity sweep started from that tree too and recorded no git state. Each was checked against commit b449372, which holds all C3 code:

| Run | Recorded digest | vs b449372 | What differs and whether it can change a number |
|---|---|---|---|
| Data build | (no digest; per-file sha256) | every rlsetup file and the build script equal, except c3_config.py | c3_config.py: constants for trials, bars and the TD3 test were **added** later. No existing constant changed. The build does not read the new ones. **Cannot change numbers.** |
| T0 | 9e634600… | differs | c3_config.py: additions only (TD3-test constants). c3_models.py: only the T2 deep-head class was rewritten after T0 started; T0 uses the C2 heads and the C2 full critic. critic_c3.py: new functions (R11, fill, T1/T2/REF plumbing) and a seed label that is unset for T0. The post-hoc fill and R11 ran on exactly b449372 and refit the critic-1 levels with the same seeds: max difference to the original predictions 0.0 over 180 checks. **Cannot change numbers.** |
| T3 | e1a18e69… | differs | c3_config.py: one added TD3-test line. critic_c3.py: the R11 additions only. The T3 script and the segment model equal b449372. **Cannot change numbers.** |
| Sweep, 14:26–15:07 UTC | b89b2257… | differs | sweep script: the LayerNorm-off size option, the report filter and the config writer. critic_c3.py: as T0, and the sweep uses none of the changed functions. The deep-head model was already equal to b449372. **Cannot change numbers.** |
| Sweep, 15:07–17:30 UTC (resume) | 42d0d058… | differs | same as T3. **Cannot change numbers.** |
| Sweep, from 17:30 UTC | e12c2e0f… | **equal** | – |
| T1, T2, REF | e12c2e0f… | **equal** (run at d6f8fe4, clean) | – |
| TD3 test (fits, referees, ascents) | cca9f526… | **equal** (run at d6f8fe4, clean) | The final report step ran later with the REF-eligibility fallback and the paired-vs-winner differences. This is report code only. |
| Bundles | c2b5ea27… | b449372 plus uncommitted edits | The bundle docstring, the query-game constant ('uniform', same behaviour) and the ReLU tie default. These cannot change the bundle weights. |

How the digests were rebuilt:
- The run-time trees were rebuilt from the recorded edit history on top of 11ad955.
- Each rebuilt tree reproduces its recorded digest exactly (T0, T3, sweep start, sweep resume) or its recorded per-file hashes (data build).
- QA independently re-ran stored jobs from these launches with the current code: sweep jobs computed before the pinned resume, a T0 main job, a T0 placebo job and two T3 jobs. Every array matched with a 0.0 maximum difference.
- Conclusion: **no rerun needed.**
- Future sweep runs now also record the git and ocd_first_lap state.

## Deviations

From the run plan (logged before the results):
- **S3-D1.** B23 rung 1 (rows S) is not run. The ladder is rung 0, then rung 2 (selected level), then L3.
- **S3-D2.** The rung-2 level is chosen per twin pair, on the summed inner-validation MSE.
- **S3-D3.** The R10.5 critic-2 candidate is the style-on T3. Style-off is reported.
- **S3-D4.** The R8.7 aux rule is judged on the round-T held-out telemetry rows.
- **S3-D5.** The random control takes the same number of steps and the same projection, with no freeze.
- **S3-D6.** The lookup control uses the candidate's Q1 over the unique setups of the context's (game, layout).
- **S3-D7.** The smoothing variant is trained with noise in critic 3 and critic 1. Its own R10.2 evaluation was not run; it is moot, because the variant is not adopted.
- **S3-D9.** The R16 table uses the critic-3 twin mean without the Barcelona head.
- **T3-D1.** Style-on T3 uses one L2 value (1e-3), not a grid.
- **T3-D3.** T3 has no Barcelona head.
- **T3-D4.** The T3 sweep uses 1 twin.
- **T3-D5.** The setup-only ablation is C2 critic 2 from the T0 run, on identical folds.
- **REF-D1.** The REF points ran F_person r1–r2 only (C3-T4.3). Their ladder therefore cannot be judged, and eligibility uses the TD3-test rung (rung 0).

Found after the runs:
- **D-R17.** The placebo permutes rows, not setup ids (R17 wording). This is secondary; the misses come from the guard (see "Placebo").
- **D-T5.** The smoothing variant did not share seeds with its base (QA M2). It is fixed for future runs.
- **D-T3.** On round E the C3-R8.7 rule fired:
  - aux-off is better on lap MAE, +0.0139 [0.0032, 0.0244];
  - the switch to aux-off and the gradient-cosine variant were not run (T3-D2 said they would be added if the run showed it).
  - The delivered T3 is aux-on.
- **D-SP.** Barcelona is reported on the matching layout only. There is no all-Spain table (0b.2).
- **D-QG.** No F1 2020 query-game TD3/Barcelona table (0b.3, superseded by 0d.1). Only the R16 rank correlations exist.

## Minor QA findings (no decision changes)

- **m3.** The random-direction control draws a new direction each step, which makes it a random walk with the same path length. A straight random direction would lose more, so the floor is, if anything, conservative.
- **m4.** The TD3 bootstrap treats the 10 runs as independent strata, but each person is a context person in 5 of them. The CIs are somewhat too narrow. This follows the R9.7 wording.
- **m5.** T3 held-out response standardisation:
  - A (layout, segment) with no or one training value, or a near-zero training sd, leaves held-out responses in raw units or very large: up to |66|, and raw speeds up to 315.
  - The model-vs-prior comparison is roughly unbiased, because both predict near 0 there. The absolute response MAE is inflated and noisy.
  - Not fixed; T3 is not adopted.
- **m6.** A T3 bundle queried with the uniform game gets the position-only segment context, without geometry. This only matters if T3 is ever used at OCD/AC; the context for uniform g would then have to be chosen explicitly.
- **m7.** Provenance gaps:
  - The sweep recorded no git state; fixed for future runs.
  - Dirty-tree launches are covered by the provenance check above. QA also re-ran stored jobs: 0.0 maximum difference.
  - Bundles record the code digest but not the git commit.
  - The TD3 digest does not include the sweep and T3 scripts it imports.
- **m8.** Hard-rule tests:
  - The unit tests use random inits. The trained-model check runs at run time on every TD3 fit (minimum mean |∂q/∂p_k| 6.7e-05, on T0|T) and on every bundle.
  - R15 checks Q1 only.
  - The test that the centred groups partition KNOB_ORDER has been added (constant knob, one-row game, k = 2, 4, 6).

## Open points for Ibrahim

1. **Placebo bar missed by the TD3 winner (C3-R17, QA B1).**
   - T0|E placebo: pair accuracy 0.558 [0.532, 0.586], and an R² gain CI above 0 (+0.0021 [0.0005, 0.0039]).
   - The T3 round-E placebo misses the pair bar: 0.531 [0.506, 0.555].
   - QA's diagnosis: the off-support guard's shape, not a leak.
     - Guard off: 0.510 [0.482, 0.543].
     - Other permutation seeds: 0.565 and 0.561.
     - 4 of 5 placebo folds stop at epoch 1–2.
   - About 70 % of T0|E's pair margin is the guard prior.
   - In the TD3 test, T0|E beats the placebo critic by +0.0199 % [0.0156, 0.0246], so its gradient is not the guard's.
   - Per R17, nothing was tuned. Your call before TD3's Q is adopted: accept T0|E with this caveat, or ask for a guard-off placebo / guard-aware eligibility analysis.
2. T3 aux rule (R8.7): run aux-off and the cosine variant for the record, or leave T3 as a negative result.
3. T2|E q_min (0.0290, above lookup): look at it in the next stage, or ignore it as a secondary.
4. Sim compliance 1: 6.2 % of support-box corners (aero 1, front share 0.355, h_F 20 mm, rake 5 mm) hit OCD's lift clamp. Add the translator's lift warning to the actor's feasibility mask, or shrink the box there.
5. Sim compliance 2: lsd_lock_coast has no effect in OCD (no engine braking). Drop it from OCD queries or keep it as a game-only knob. It stays a critic input under the hard rule.
6. Sim compliance 3: diff "open" maps to 0 for F1 2020/23 but to 0.10 for F1 24–26 (the menu minimum 10 %). Keep, or map "unlocked" to 0.
7. Sim compliance 4: the critic's feasibility holds only for sf70h_f1 / sf70h_tum geometry. OCD queries must use those cars; sf70h_f1 needs the f1 worktree on the path.
8. Sim compliance 5: geometry reads ocd_lap.track.ROOT and closed_path (read-only, outside the public list). Accept, or set the TUM directory explicitly. The dirty-tree runs are covered by the provenance check above. The sweep config gap is fixed for future runs.
9. Sim compliance 6: the Baku centre line self-intersects, so it is not usable as an OCD track. It is only used for style and z. Check its features before relying on them.
