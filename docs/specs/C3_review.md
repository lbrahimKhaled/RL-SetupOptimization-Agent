# C3 critic trials: architecture review (rl-architect, 22 Nov 2026)

**Verdict: APPROVE-WITH-AMENDMENTS.** Section 0 stands and nothing here reopens it. Three items would have blocked the draft as written:
- **C3-R1:** round T has no within-cell pairs, so the pair-accuracy rules cannot be computed on round T.
- **C3-R2:** the two rounds must share one data build, one set of labels and one fold assignment.
- **C3-R3:** the decision-8 map puts about half of all F1 2020 rows outside the OCD box. That is Ibrahim's call.

The binding amendments below fix R1 and R2. R3 becomes a config switch, and the data build waits for Ibrahim's answer on it (Needs Ibrahim 1). Everything else can be coded now.

Where this review and the draft differ, this review wins. Everything in C2 that neither file changes stays binding.

Evidence tags: [D] measured read-only (check scripts `a1`–`a9`, `b1` in runs/critic_c3/arch_checks, gitignored); [C] read in code; [F] formulation or a binding decision; [P] paper (named); [J] my judgement.

## Evidence

**E1. Rows and pairs [D]**
- **Telemetry folder:** 1,448 setups and 1,448 laps (F1 2020 256, F1 23 294, F1 24 214, F1 25 332, F1 26 352). All are Time Trial and dry.
  - **Every row is its own (user, track) cell in every game.** No cell has a second setup, so round T has **0 within-cell pairs**.
- **`f1_2020_all_team_setups.csv`:** 2,565 rows, all dry, 201 users.
  - Sessions: Race 894, TT 822, Qualifying 579, Q1/Q2/Q3 270.
  - Union with the F1 2020 telemetry setups (dedup by setup id): 2,567 rows, **846 within cell × session pairs** from 64 persons; Barcelona 28.
  - 140 of the 256 F1 2020 telemetry cells also have other setups of the same user on the same track.
- **`f1laps_f12020_all_teams_clean.csv`:** has no user column. It has 188 ids that are not in the team file; 176 of those are Wet, which leaves 12 dry extras.
- **F1 23 and F1 24 exist only as telemetry rows**, so they add regression signal and no pairs.

**E2. Decision-8 map run through the C2 code (`game_to_knobs` + `out_of_bounds`) [D, C]**

| Game | Rows outside the OCD box | Cause |
|---|---|---|
| F1 2020 telemetry | **149 / 256 (58.2 %)** | all χ < 0.35 |
| F1 2020 team | **1,280 / 2,565 (49.9 %)** | χ (2 on K_φ) |
| F1 23 | 0 / 294 | |
| F1 24 | 1 / 214 | χ |
| F1 25 | 1 / 332 | χ |
| F1 26 | 11 / 352 (3.1 %) | χ |

- F1 2020 χ: p1 0.11, median 0.30–0.35, p99 0.55–0.56.
- After the drop, F1 2020 keeps 1,287 rows and **206 of its 846 pairs** (Barcelona 10 of 28). The drops cluster within cells, which is why the pair loss is larger than the row loss.
- Cause: F1 2020 players run a soft front and stiff rear "combined" spring (median clicks: front 2, rear 4 of 11). On the F1 25 span this gives a rear-biased roll split.
- The game levels differ a lot in normalised p. Medians, F1 2020 / F1 23 / F1 24 / F1 25 / F1 26:
  - LSD drive: −0.6 / −0.8 / +0.6 / +1.0 / +1.0;
  - χ: −0.56 / +0.50 / +0.05 / −0.34 / −0.26.

**E3. Telemetry quality [D]**
- **`time_mapping` unit is ms.** With (0, 0) prepended, t_end / lap has a median of 0.9988 in all five games.
- **F1 2020 has 54 laps with non-monotone time and 57 with non-monotone distance.** From about 85 % of the lap on, the samples of another lap follow (e.g. Australia: 66,437 ms at 4,540 m, then 14,478 ms). All 45 F1 2020 closure failures are among these 54.
- Other games: 0 non-monotone laps; 1–3 closure failures each.
- **F1 2020 Abu Dhabi and Singapore steering channels have a monotone prefix of only 2,799 / 4,742 m**, against 5,540 / 5,060 m in the time map.
- **Segment table (50 segments)** is buildable on 202 / 293 / 214 / 331 / 349 laps. About 1 % of segments sit on a time-map gap > 50 m.
- **Tyre temperature** exists on 0 / 21 / 21 / 191 / 352 laps (F1 2020 / 23 / 24 / 25 / 26).
- **Steering scale differs by game.** Median per-lap mean |steer|: 0.173 / 0.144 / 0.098 / 0.118 / 0.126. Median per-lap max |steer|: 0.97 / 0.84 / 0.57 / 0.72 / 0.68, so F1 2020 saturates at 1.0 on many laps.

**E4. Layouts and geometry [D, C]**
- **F1 2020 uses older layouts.** Lap distance:
  - Abu Dhabi 5,540 m, Australia 5,290 m, Singapore 5,060 m, against 5,270 / 5,270 / 4,920 m in F1 23–26;
  - Spain 4,640 m, with a median lap of 76.5 s against 71.6–74.4 s.
- France, Russia and Vietnam exist only in F1 2020 and have no entry in `TRACK_GEOMETRY`.
- **C2 gate run on F1 2020 laps:** Sochi (TUM) 0.852 passes. These fail the 0.85 bar:
  - Spain: TUM Catalunya 0.818, bacinger 0.801;
  - Zandvoort: 0.842;
  - Melbourne: 0.72–0.74.

  F1 25 laps on the same Zandvoort file reach 0.938. F1 2020 steering is a weaker alignment signal.
- **F1 23 Spain:** bacinger 0.915 passes; TUM Catalunya 0.801 fails.
- [C] **The OCD driving runs use racetrack-database `Catalunya`** (`rlsetup/driving/train_config.py:454, 597`; L = 4,650 m). C2 rejected that file against F1 25/26 laps, and it does not match F1 23 either. It is the closest of the two files to F1 2020, but it is still below the gate.

**E5. Small label groups [D]:** in round T, (game, track, TT) groups have 3–21 rows (F1 23 Abu Dhabi 3; F1 24 Abu Dhabi, Austria and Japan 4).

**E6. F1 24 patch eras [D]:** 3 rows before 10 Jun 2024, 29 between 10 Jun and 8 Jul, 182 after.

**E7. Compute [D, C]**
- C2 critic-3 fits measured 11–14 s median (max 49 s) on 1 thread, with 3 weight decays, about 150 epochs and the guard on (`runs/critic_c2/*/fits/R3`).
- Micro-benchmark, Adam step at batch 256, 1 thread (ms per step):

| Network | ms / step |
|---|---|
| C2 GroupCritic 4 × 16 | 0.22 |
| Fused + LayerNorm, 16 × 1 | 0.15 |
| Fused + LayerNorm, 64 × 2 | 0.31 |
| Fused + LayerNorm, 256 × 3 | 1.26 |

- scikit-learn and lightgbm are **not** in the venv.

## Verdict per layer

| Layer | Verdict |
|---|---|
| Data sources and dedup | APPROVE-WITH-AMENDMENTS (R2, R12) |
| Older-game map (decision 8) | APPROVE-WITH-AMENDMENTS. The map is binding; its box outcome for F1 2020 is Ibrahim's (R3) |
| Telemetry QC, layouts, style | CHANGES-REQUIRED → amended (R4, R5, R6) |
| Labels and nuisance | APPROVE-WITH-AMENDMENTS (R2, R12) |
| Two rounds | CHANGES-REQUIRED → amended (R1, R2) |
| Common model rules | APPROVE-WITH-AMENDMENTS (R7, R15) |
| T0 | APPROVE-WITH-AMENDMENTS (R13) |
| T1 fused | APPROVE (init: ARCH 1) |
| T2 bigger heads | APPROVE-WITH-AMENDMENTS (R11) |
| Capacity sweep and the line | CHANGES-REQUIRED → amended (R7) |
| T3 segment model | CHANGES-REQUIRED → amended (R8, ARCH 2–3) |
| Evaluation | APPROVE-WITH-AMENDMENTS (R1, R17) |
| TD3 test | CHANGES-REQUIRED → amended (R9) |
| Selection rule | CHANGES-REQUIRED → amended (R10) |
| Compute | APPROVE-WITH-AMENDMENTS (R14, budget below) |

## Findings and binding amendments

### C3-R1 (BLOCKING). Round T has no setup ranking
[D] E1. [F] C2 addendum fact 1: one row per cell cannot separate a setup effect from a driver effect.

**Amendment.**
1. **Round T metrics are prediction metrics only:** R² gain over nuisance-only (B14) and MAE (B14), on F_person and F_cell.
2. **Every pair-accuracy number in C3 is computed on round E's held-out within-cell × session pairs**, for models of either round. Round-T models are cross-scored on round E pairs. This is the reverse of draft §4 and is added to it.
3. The draft's direction stays too: both rounds are scored on the held-out telemetry rows, with prediction metrics.
4. In round T, the C1-R12 group rule uses only its R² clause. The placebo bar in round T is R² gain ≤ 0 (R17).
5. The report states plainly: "round T cannot measure setup ranking; its models are judged on lap-time prediction and on round E's pairs."

### C3-R2 (BLOCKING). One build, one label, one fold assignment
[C] `folds.py` keys every fold to `data_hash`. Two builds would give one person different folds in the two rounds. That breaks the pairing and leaks persons when models are cross-scored.

**Amendment.**
1. **One data build = round E.** It contains every source and every filter: box (R3), B1, the hard cut and the QC of R4.
2. **Round T = the subset of round E rows with an accepted telemetry lap.** They keep:
   - E's labels (B1 is computed once, on E);
   - E's `data_hash`;
   - E's fold assignment, by restriction.
3. Assert in code that T ⊆ E row-wise and that `folds_T == folds_E[T]`.
4. Dedup across sources by `setup_id` (the 677 F1 25/26 telemetry setups already in `setup_data/`), then by setup URL.
5. **B1 in small groups:** a (game, track, session) group with fewer than 10 rows skips the robust-z drop. Only the hard cut applies, and the group is flagged. With n = 3 the MAD is not a scale.
6. Cross-round metrics are only pairs and group-demeaned errors (SST_w of B14), so a label-constant difference cannot enter.

### C3-R3 (BLOCKING, **Ibrahim decides**). F1 2020 against the OCD box
[D] E2.
- The decision-8 map is binding. Under it, **F1 2020 breaks the C2 ≤ 5 % stop rule tenfold** (58 % / 50 %) on χ alone.
- The C2 code raises `ValueError` at this point, so F1 2020 currently cannot be loaded.
- The failure is evidence that "same physical span" does not hold for the pre-2022 combined spring [J], which matches the research note §2.
- Options:
  - **(a)** Keep only the in-box F1 2020 rows (1,287 rows, 206 pairs). Waive the stop rule for F1 2020 only and report it. This is selection on p, so E[y|p] is unbiased, but 75 % of F1 2020 pairs are lost.
  - **(b)** Keep all F1 2020 rows with their mapped p even where it lies outside [−1, 1].
    - The formula stays the same; values below −1 enter as inputs.
    - `support_box` and the guard are clipped to [−1, 1].
    - TD3 never proposes these values, but the critic learns the χ slope near the edge.
    - All 846 pairs are kept.
    - It depends on how "same [−1, 1] normalisation" in §0.2 is read: as the same formula, or as values inside [−1, 1].
  - **(c)** Exclude F1 2020. This contradicts decision 6.
  - **(d)** Give F1 2020 its own fitted suspension/ARB constants. This contradicts decision 8.
  - Clipping χ onto the edge is rejected: it would distort 50 % of the rows.
- My recommendation: (b) as the primary, with (a) as a single T0 sensitivity run on F_person repeat 0.

**Amendment (any option):**
- `DataConfig.older_game_box ∈ {'drop','keep_outside','exclude_game'}`;
- the box report per game and per knob;
- an `outside_box` flag per row, stored;
- the stop rule stays active for F1 23–26.

### C3-R4 (MAJOR). Telemetry QC for older games
[D] E3. The C2 R3 closure test misses 9 non-monotone F1 2020 laps.

**Amendment (added to R3):**
1. A lap is accepted for **style** only if:
   - time and distance are strictly increasing over the whole lap; and
   - closure ≤ 1 %; and
   - the last sample distance of each channel used is within 2 % of the time map's last key.
2. For **segment targets**:
   - use the monotone prefix if it covers ≥ 90 % of the time-map length;
   - mask every segment beyond the prefix, and every segment that overlaps a time-map gap > 50 m;
   - the lap's own lap-level row is unaffected (its label is the official lap time).
3. Counts per game and per reason go to the summary. Expected rejections: about 54 F1 2020 laps for style and about 25 for segment truncation.

### C3-R5 (MAJOR). Track key = (game, layout), and geometry per (game, track)
[D] E4. A per-track key would give F1 2020 rows the z, style centring, Barcelona head and segment context of a different layout.

**Amendment.**
1. **Canonical track key = layout key.** F1 2020 `abudhabi`, `australia`, `singapore` and `spain` get their own keys (e.g. `spain_pre2023`). Every other (game, track) maps to the existing key when its lap distance is within 0.5 % of the F1 25/26 median and its gate passes.
2. **The geometry gate runs per (game, layout).** Candidate lists:
   - Sochi: TUM `Sochi`;
   - older layouts: the TUM YasMarina / Melbourne / Catalunya files first (the ones C2 rejected for the newer layouts), then sourced files;
   - France (Paul Ricard) and Vietnam (Hanoi): to be sourced (Needs web-researcher 1). C2 decision 7 holds: no track is dropped.
3. For F1 2020, z uses the B3 relaxed bar (median |corr| ≥ 0.80 plus the length test). The full 0.85 bar still applies to the style geometry numbers, so most F1 2020 tracks get NaN geometry numbers. The NaN rule of B4 handles that.
4. **The Barcelona head (B11) and Barcelona-first reporting use the layout Ibrahim picks** (Needs Ibrahim 2). Until then, use the F1 23–26 `spain` layout as in C2. F1 2020 `spain_pre2023` is reported as its own row.

### C3-R6 (MAJOR). Steering scale per game before style
[D] E3: up to a 1.8× difference in mean |steer|, and saturation in F1 2020. C2 decision 5 (115°/unit) was fixed on F1 25/26.

**Amendment.**
- The adapter multiplies older-game steering by an **assumed** per-game factor before style extraction: k_game = median per-lap mean |steer| of F1 25/26 laps ÷ that of the game, on the tracks both share, fitted once and labelled "assumed" like the decision-8 constants. F1 25/26 stay at k = 1.
- For F1 2020 laps whose max |steer| ≥ 0.99, `S_corner_peak_angle` is set to NaN (censored). The B4 NaN rule applies.
- Report the share of style variance explained by game, per number, before and after the rescale. If game still explains > 0.05 of any number, flag it in the report; nothing else changes.

### C3-R7 (MAJOR). Capacity sweep and the line
[J] Problems with the draft rule:
- the "line" uses pair accuracy, which does not exist on round T (R1);
- pair accuracy is a coarse, noisy metric (SE ≈ 0.012 at n ≈ 3k pairs);
- the LayerNorm switch at width 64 / depth 2 adds an architecture step to the curve;
- choosing on F_person r0 and then reporting r0 is selection on the test set.

**Amendment.**
1. **Architecture across the grid:** Linear → LayerNorm → SiLU on **every** hidden layer at **every** size of the T1/T2 sweeps (BRO arXiv:2405.16158, Fig. 5; RLPD arXiv:2302.02948, §4.2 [P]), so that only the size varies. The LayerNorm-off run at the selected size stays as the draft says.
2. **Weight-decay grid {0, 1e-5, 1e-4, 1e-3}** at every sweep size. The guard is on, as in production; 1 twin; F_person r0.
3. **The line.**
   - Primary: held-out R² gain (B14) on F_person r0.
   - Co-condition, round E only: pair accuracy within one SE of its best.
   - Selected size = the **smallest parameter count** whose metric is within **one paired person-cluster bootstrap SE of (metric(size) − metric(best))** of the best, on both conditions.
4. **Recorded per size:**
   - train / held-out R² gain and MSE;
   - pair accuracy (round E);
   - inner-validation MSE, chosen weight decay, best epoch, parameter count;
   - **mean ‖∂q/∂p‖ on training rows and on 2,000 points uniform in the support box.** A growing off-support gradient is the TD3-relevant sign of overfitting.

   The plot shows train and held-out curves with the line drawn.
5. **Honest numbers.** F_person r0 is labelled "selection set". The C2 evaluation of the selected size reports F_person r1–r2 and F_cell r0–r2 as confirmatory, plus r0 separately.

### C3-R8 (MAJOR). T3: architecture, targets and losses
[J, D]
- **Cost of the draft's shared trunk:** a per-(row, segment) trunk costs 50× a lap model on round E. Rough figure: 64 × 2 LayerNorm ≈ 14 min per fit at 1 thread, and about 60 fits per round, which is over budget.
- **Time share** sums to 1 by construction, so it carries no lap-time information in the sum.
- **Tyre temperature** is game-confounded (E3), and OCD has no counterpart.

**Amendment.**
1. **Two-tower, bilinear model** (satisfies §0.5: neural, differentiable in p):
   - setup tower a = A(p, e, ẑ, ĝ) ∈ R^K, K = 16, Linear → LayerNorm → SiLU;
   - segment tower b_s = B(c_s, ẑ, ĝ) ∈ R^K, one output head per target family;
   - segment time contribution ŷ_s = ⟨a, b_s⟩ + μ_s, where μ_s is the in-fold (game, layout, segment) prior;
   - **J_setup = Σ_s ⟨a, b_s⟩ = ⟨a, Σ_s b_s⟩**, so the lap cost no longer depends on the number of segments;
   - responses r_{s,j} = ⟨a, B_j(c_s, …)⟩ + μ_{s,j}.

   The draft's shared trunk is allowed **as a variant on round T only**, where it is cheap.
2. **Segment-time target:** y_s = 100 (t_s − m̃_s) / M̃, where m̃_s is the in-fold median segment time and M̃ the median lap of the (game, layout, session) group. It is additive: Σ y_s equals the lap % gap up to a group constant, which the fixed effect absorbs (ARCH 3).
3. **Response targets:** mean / min / max speed, mean throttle, mean brake, mean |steer| (after R6). Each is standardised per (game, layout, segment) on training folds. **Tyre temperature is dropped.**
4. **Loss:**
   - L = L_lap/σ²_lap + (1/K_aux) Σ_k L_k/σ²_k, where each σ² is that task's in-fold nuisance-only residual variance and segment time is one of the K_aux tasks;
   - masked entries are excluded;
   - the lap-level nuisance (B7) is apportioned to segments as nuis·m̃_s/M̃, so the segment predictions sum to the lap prediction;
   - the guard (B12) acts on J.
5. **Segment context** needs an accepted, aligned geometry for that (game, layout). Without one, the lap trains through the lap loss only (counted). The context is never derived from telemetry.
6. **Response-accuracy claims** use the style-off T3, because style comes from the same lap's throttle, brake and steering. The style-on numbers are reported but are partly circular.
7. **Aux weighting (pre-registered):**
   - the delivered T3 is aux-on, equal weights;
   - it switches to aux-off iff aux-off beats it on F_person r0 lap MAE with the paired CI excluding 0;
   - the Du et al. cosine variant runs only if the aux-on − aux-off point estimate is worse, and is adopted only with a CI excluding 0 against both.

### C3-R9 (MAJOR). TD3 test, made exact
The draft follows `critic_for_td3_actor.md` §3.2. These details are fixed now [J, P]:
1. **Candidates and their score.**
   - Candidates are the delivered rung of each trial's critic 1 (B23 ladder; R10) and T3, from both rounds. The candidate is trained on half A from round E or round T rows, as in production.
   - The ascent runs on the production score `q_min`, so twins are included (TD3 Sec. 4.2 [P]).
   - The critic 3s of T0/T1/T2 and a shuffled-setup placebo also go through the test, as references only.
2. **Referees:**
   - trained on **round E rows of half B** for every candidate, so candidates from both rounds face the same referee;
   - targets are the nuisance-only residuals of a B7 nuisance model fitted on B;
   - inputs are (p, ẑ, ĝ), style-free.
3. **Referee families:**
   - **GBT:** scikit-learn `HistGradientBoostingRegressor`, as a dev-only dependency like pandas in C2. Fixed settings: max_iter 300, learning_rate 0.05, max_leaf_nodes 15, min_samples_leaf 40, l2 1.0, early stopping on a 10 % person split.
   - **kNN:** k = 32, within game, on [p, ẑ], uniform weights.
   - **T0 ensemble:** 5 T0 critic 3s. It is reported, and used for the gradient cosine, but **excluded from the primary mean**: it shares the inductive bias of the NN candidates and would favour T0. GBT and kNN are piecewise constant, so they cannot reward a run-away to the box edge.
   - Each referee is validated by its pair accuracy on held-out half-A pairs. A referee with CI low ≤ 0.5 is reported but dropped from the primary mean. If both are dropped, the test is "uninformative" and R10's fallback applies.
4. **Referee gain** is in % lap time, the mean of the qualifying referees. There is no z-scoring (ARCH 4).
5. **Contexts and ascent.**
   - Contexts: 500 B rows with style; g = the row's own game; start p = the row's setup.
   - Ascent: **normalised gradient steps** p ← Π(p + 0.05 ∇q/‖∇q‖). Every candidate then moves the same distance per step, whatever the size of its gradient.
   - Π projects onto [−1, 1]^15. A context freezes at its last state when the next step gives K_b < 0 (`knob_feasibility`) or leaves the distance budget.
   - Every step is logged. The draft's t grid is used for the curves.
6. **Distance budget per (game, layout):** d(p) = L2 distance from p to the nearest **unique** B setup of that (game, layout); D* = p95 of the leave-one-out NN distances among the unique B setups (pooled within game if there are fewer than 20 unique setups).
7. **Primary metric:** mean referee gain at each context's freeze point (budgeted ascent).
   - CI: person-cluster bootstrap over context persons, pooled over the 10 runs, with runs as strata.
   - **Floor:** a candidate counts as "has a usable gradient" only if its primary metric beats both the random-direction control (same path length, same projection) and the placebo critic, with paired CI low > 0.
8. **Secondary (report only):**
   - claimed gain, the claimed − referee gap, and the fraction of knobs at ±1;
   - **lookup control:** the best A setup of the same (game, layout) by the candidate's own q, scored by the referees;
   - the cosine of ∂q/∂p with the T0 referee ensemble;
   - the fraction of freeze points whose nearest real neighbour is an older-game row.
9. **Ensemble add-on:** as the draft says, report only. k ∈ {0, 0.5, 1, 2}; members are bootstrapped by person.

### C3-R10 (MAJOR). Selection rule (replaces draft §5 "Selection rule"; pre-registered, written to `bars.json` before training)
[F] C2 spec §12.21: TD3's Q must always see the driver style.
1. **Every trial's critic 1 goes through the B23 ladder against its own critic 3** (same trial, size, fold, repeat and twin), with the C2 critic-1 bars. The delivered rung is the candidate. Selecting a style-free critic is excluded by §12.21.
2. **Eligible:** a candidate is eligible iff its F_person pair accuracy **at e = 0 on round E pairs** (R1), on repeats r1–r2 (R7.5), is non-inferior to T0's, with paired CI low > −0.02.
3. **Winner:** among the eligible candidates that pass the R9.7 floor, the best primary TD3 metric wins. A tie (the paired CI of the difference includes 0) goes to the smaller parameter count, then to T0 > T1 > T2 > T3.
4. **Fallbacks:**
   - If no candidate passes the floor, or the test is uninformative (R9.3), TD3's Q stays the C2-procedure critic 1 (T0, round E). The report states "no architecture shows a usable gradient advantage on game data".
   - T3 becomes TD3's Q only by Ibrahim's call, as the draft says.
5. **Critic 2:** the T3 model replaces critic 2 iff:
   - its lap MAE on round-T held-out telemetry rows beats C2-procedure critic 2 (T0) **and** nuisance-only, with paired CI excluding 0, on F_person **and** F_cell (r1–r2 / r0–r2);
   - whichever round it was trained on.

   Otherwise critic 2 remains a negative result, as in C2.
6. **Only the comparisons in items 2–5 are confirmatory.** Every other paired Δ in §3–§4 is descriptive and is labelled so.

### C3-R11 (MINOR). PCA groups with five games
[D] E2 levels.
- An uncentred PCA axis would encode game identity, not setup co-adjustment.
- **Amendment:**
  - in both rounds, groups for every grouped trial (T0, T2) come from PCA (k = 4, varimax, deduplicated, in-fold) on **p centred per game** on the training rows; the heads still see raw p;
  - report once, on round E, the C2 uncentred grouping next to it (adjusted Rand index (ARI) and pair accuracy, F_person r0, 1 twin);
  - round T fits its own groups (ARCH 5);
  - test: the groups partition `KNOB_ORDER`.

### C3-R12 (MINOR). Sources and nuisance housekeeping
- Rows without a user (the "clean" file) are excluded and counted: they have no person, fold or driver offset. That file is used only for dedup cross-checks.
- Q1/Q2/Q3 map to Quali (already in `session_of`; add a test).
- `patch_era` has 2 levels: before 8 Jul 2024 (32 rows), and after. The 3 rows before 10 Jun cannot support their own level.
- B1's real-world T_ref is season-matched to the game (2020 poles, else 2019 for tracks not raced in 2020). Vietnam has none: flag it, no hard cut.
- Engine braking (F1 24), tyre pressures and brake pressure stay out (decision 2).
- Report the per-knob SD per game. A knob that is near-constant in a game (F1 26 rear camber: 2 values) is learned from the other games.

### C3-R13 (MINOR). What T0 is
T0 is the C2 **delivered configuration**:
- B8–B12 with twins, the guard and the Barcelona head;
- the B23 ladder;
- B21 off;
- Quali kept.

The C2 sensitivity suite (R3b, R3c, R3d, R8) is not rerun. T1/T2/T3 inherit the same settings.

### C3-R14 (MINOR). Execution
- **"4 threads"** means 4 worker processes, each with `torch.set_num_threads(1)` and one fit per job. This keeps the C2 bit-reproducibility; C2's report notes that its 8-thread run may differ in the last bits.
- Use the C2 resumable fit cache, and write `bars.json` before training.
- R0 smoke on F_person r0, fold 0, with a timing projection; the full budget is reported before the full run.

### C3-R15 (MINOR). Hard-rule test, extended
The test (draft §2) runs on every delivered or candidate model, T3 and the bundles included. It asserts:
- p is (…, 15) in `KNOB_ORDER`;
- for every k, mean |∂q/∂p_k| > 1e-6 %/unit on 256 training rows and on 256 support-box points;
- for grouped trials, every knob is in exactly one group.

The bundle also exports the per-game support box.

### C3-R16 (MINOR). Query g with five games
- C2 R8 (uniform g) stays the default. With five games, though, it gives the F1 2020 column (2017–2021 rules, the era of the SF70H) the same weight as four ground-effect games.
- **Amendment:** report Spearman of Ĵ over 2,000 support-box setups:
  - between every pair of single-game g;
  - between uniform g and each single-game g;
  - for Barcelona and pooled.
- The choice of query g is Ibrahim's (Needs Ibrahim 3).

### C3-R17 (MINOR). Placebo per trial
- Runs on F_person r0 only (5 fits per trial and round).
- p is permuted within (game, layout) across setup ids in training; scoring uses the real test p.
- **Bar:**
  - round E: pair accuracy CI includes 0.5;
  - both rounds: R² gain CI includes 0 or lies below it.
- If missed, stop and report an implementation fault (a leak). Do not tune.

## [ARCH] rulings (draft §7)

1. **Fused-net initialisation of critic 1.**
   - Critic 1 of trial X at size (w, d) copies critic 3 of trial X at the **same** (w, d), fold, repeat and twin, LayerNorm parameters included. C2's widths do not matter.
   - Add zero-initialised e-columns to the **first** linear layer only; W comes from PCA (B9). With zero e-columns the pre-LayerNorm activations are unchanged, so critic 1 equals critic 3 at initialisation.
   - Inherited weights are frozen in the fine-tune (B9).
   - Test: equality at initialisation to 1e-7 with LayerNorm, and bit-identical inherited weights after the fine-tune.
2. **Segment trunk vs T1:** separate, no weight sharing.
   - Sharing would couple two trials that are being compared, and make T3's gain unattributable.
   - Aux-off (R8.7) is T3's own control.
   - The two-tower design of R8 is a different architecture anyway.
3. **Segment-time target: % contribution to the lap gap** (R8.2).
   - Not time share: shares sum to 1, so their sum carries no lap-time information.
   - Not absolute seconds: they scale with track length and are not additive to the % label.
   - Responses are standardised per (game, layout, segment).
4. **Referees and the distance budget:** as R9.2–R9.7.
   - GBT + kNN make up the primary referee mean, in % units; the T0 ensemble is report and cosine only.
   - Budget: p95 of leave-one-out NN distances among unique B setups per (game, layout); per-context freeze.
5. **Round T groups:** its own in-fold PCA on game-centred p (R11), with ARI against round E reported. C1-R12 decides on its R² clause only (R1.4). Round T stays a self-contained round, as decision 7 intends.
6. **Compute cut** (only if the R0 projection exceeds 6 h at 4 workers), applied in this order:
   1. the ensemble add-on to k ∈ {0, 1};
   2. the segment-count sensitivity (40 / 100);
   3. the T3 shared-trunk variant;
   4. the LayerNorm-off and uncentred-group reports;
   5. sweep depth 3 only for widths ≤ 64;
   6. the TD3 test from 5 to 3 splits.

   Never cut: folds, bars, placebos, round T, the hard-rule test, or the B23 ladder. The draft's "sweep only depth {1, 2}" comes after items 1–5.

## Compute budget at 4 workers (1 thread each) [D for unit costs, J for counts]

| Block | 1-thread hours |
|---|---|
| T1 sweep, round E (15 sizes × 5 folds, 4 weight decays, guard) | ≈ 0.8 |
| T2 sweep, round E | ≈ 1.9 |
| Both sweeps, round T | ≈ 0.15 |
| C2 evaluation of T0/T1/T2 at the selected sizes, both rounds (≈ 85 heavy + ladder + shuffles each) | ≈ 2.5 |
| Placebos | ≈ 0.15 |
| T3 (sweep on T, two rounds, ablations, sensitivity) | ≈ 1.6 |
| TD3 test (10 half-splits × about 9 candidates + referees + ensemble add-on) | ≈ 1.2 |
| **Total** | **≈ 8.3** |

- With a ×1.3 contention factor for the running driving job and about 85 % parallel efficiency: **≈ 3.2 h wall at 4 workers (range 2.5–4.5 h)**.
- That is under the 6 h threshold, so no cut is planned. The R0 smoke replaces these estimates before the full run.

## Risks to watch

| Risk | Metric that reveals it |
|---|---|
| Older-game map wrong beyond the χ case (assumed constants) | per-game mean residual and per-game pair accuracy; game × knob first-layer weight norms; R16 cross-game Spearman |
| Old-game rows widen the support so TD3 moves into regions only F1 2020 or F1 23 cover | per-game support box; share of R9 freeze points whose nearest neighbour is an older-game row |
| Bigger nets fit noise in ∂q/∂p while the held-out loss stays flat | ‖∂q/∂p‖ off support vs size (R7.4); claimed − referee gap growth in R9 |
| Style becomes a game or device proxy after adding games | game share of style variance after R6; corr(e, game one-hot) |
| T3 segment heads learn driver skill (one lap per cell) | style-off vs style-on response accuracy; placebo; aux-on vs aux-off lap MAE |
| Referees too weak to judge | referee held-out pair accuracy (R9.3); "uninformative" flag |
| Barcelona target mismatch (OCD Catalunya ≠ F1 23–26 Spain) | the gate table per layout; Barcelona residuals per layout |
| F1 2020 telemetry artefacts left after QC | per-game style distributions; segment closure Σ y_s vs lap gap per game |
| Selection optimism from the sweep | r0 vs r1–r2 gap for the selected size |

## Needs Ibrahim
1. **F1 2020 against the OCD box (C3-R3).** Options:
   - (a) in-box rows only (206 of 846 pairs);
   - (b) keep all rows with p outside [−1, 1] allowed as inputs; support and TD3 stay inside [−1, 1];
   - (c) exclude F1 2020;
   - (d) F1 2020-specific constants.

   My recommendation: (b), with (a) as a sensitivity run. Your hard rule's "same [−1, 1] normalisation" decides whether (b) is allowed.
2. **Which Barcelona layout is the target?**
   - OCD's driving runs use racetrack-database Catalunya (4,650 m). It fails the gate against F1 23–26 Spain (0.80) and matches F1 2020 Spain best (0.818; that game has the pre-2023 layout, unconfirmed).
   - Should the Barcelona head and the Barcelona-first numbers use F1 2020 Spain, F1 23–26 Spain, or both (separate heads)?
   - Related: which layout is your AC Barcelona?
3. **Query g at OCD/AC:** uniform over the five games (C2 R8), F1 2020 only (closest era to the SF70H), or the ground-effect games only?
4. **Confirm the assumed per-game steering factor (C3-R6)** that puts older-game steering on the F1 25/26 scale before style extraction.

## Needs web-researcher
1. Centre lines (licence-compatible) for Paul Ricard (2018–2022 F1 layout), Hanoi (F1 2020 game layout), and the pre-2021 Yas Marina, pre-2022 Albert Park and pre-2023 Marina Bay layouts, if the TUM files fail the per-layout gate.
2. Does F1 2020 (game) use the Catalunya layout with the turn 14–15 chicane, and do F1 23 / F1 24 use the 2023 layout without it?
3. Is f1laps' F1 2020 steering channel the device input or the post-assist value, and is there a known reason for its saturation at 1.0? This is for the report text of R6.
