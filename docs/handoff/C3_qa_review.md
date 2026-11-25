# C3 QA review (critic trials)

Scope: branch `critic-c3`, commits b449372 + d6f8fe4 on top of 095d6d8, plus the uncommitted working-tree edits present on 22 Nov evening (`c3_config.py`: tie default -> 'relu', `QUERY_GAME`; `critic_c3_td3.py`: REF eligibility in the report; small edits in `c3_bundle.py`, `critic_c3_eval.py`). Finished runs under `runs/critic_c3/` (T0, T1, T2, T3, REF, sweep, td3; smokes ignored). Binding texts: spec sections 0, 0b, 0c, 0d; C3_review.md; C3_review_td3.md; deviations in C3_coder_report.md.

"Verified" = checked by running code or re-computing from the stored run files. "Suspected" = from reading only.

## Verdict: CHANGES-REQUIRED

The code is careful and largely matches the spec; folds, halves, twins, the TD3 layouts and the selection arithmetic all check out, and the runs are bit-reproducible. Two things stop sign-off: a pre-registered placebo bar (C3-R17) was missed by the very model that wins the TD3 test (T0, round E) and by T3 round E, and nothing reports it; and the REF eligibility fix that turns "pending" into a real result is still uncommitted and untested.

## Tests

`.venv/bin/python -m pytest -q tests/test_c3_*.py` (2 threads): **49 passed in 1.37 s** (verified).

## Findings

### B1 (BLOCKER). Placebo bar C3-R17 missed by T0 round E (both bars) and T3 round E (pair bar); not reported
- Verified from `T0_*/metrics.json`: T0|E placebo pair accuracy 0.558, CI [0.532, 0.586] (bar: CI must include 0.5); R2 gain CI [0.0005, 0.0039] (bar: includes 0 or below). `bar_pair_acc_ok: false, bar_r2_ok: false, passes: false`.
- Verified from `T3_*/metrics.json`: T3|E placebo pair accuracy 0.531, CI [0.506, 0.555], `pair_acc_ok: false`.
- T1|E and T2|E pass. The round-T placebos are judged on R2 only (C3-R1.4) and pass, but their round-E pair accuracies also sit above 0.5 (T0|T CI [0.538, 0.595], T1|T [0.515, 0.573], T2|T [0.517, 0.575]).
- R17 says: missed -> stop and report an implementation fault. The coder report and the TD3 selection do not mention it, and T0|E is the TD3 winner / fallback.
- Diagnosis (verified by refitting the five T0|E placebo folds outside the repo):
  - original permutation 0.558; two other permutation seeds 0.565 and 0.561 -> not a seed accident;
  - same fits with the guard switched off: 0.510, CI [0.482, 0.543] -> back at chance;
  - 4 of 5 placebo folds stop at epoch 1-2, so the placebo J is mostly the guard's shape.
  - So this is not a label leak through the permutation; the off-support guard itself ranks within-cell pairs at about 0.56. T0|E's real critic 3 scores 0.584 on the same set, so roughly 70 % of T0's above-chance pair accuracy is reproduced by a guard-only, setup-blind critic.
- Why it matters: R10.2 eligibility and every pair-accuracy comparison against T0 measure "setup signal + guard prior". A trial with a weaker guard imprint (T1 fused: placebo 0.516) is penalised against T0 for something that is not setup knowledge.
- Fix: report both misses with this diagnosis in the results document and put it to Ibrahim before the TD3 Q is adopted (R17 forbids tuning). Suggested extra rows for the report: placebo pair accuracy with the guard off for T0/T3 round E, and each trial's real-minus-placebo pair accuracy.

### M1 (MAJOR). REF candidates showed eligibility "pending" and were silently dropped from the pool
- Cause (verified): the REF run evaluates F_person r1-r2 only (C3-T4.3), so `critic1_bars` cannot evaluate any B23 rung (it needs F_cell). `critic_c3_eval.py` then sets `b23_ladder.delivered = 'pending'`. The committed `report()` in `critic_c3_td3.py` looked up eligibility under that rung, found none, wrote `eligible: None`, and the pool filter treated None as "not eligible", without any warning. `td3_report_before_ref_eligibility.json` shows this; REF_td3_paper_silu_ln had the highest primary (0.0216 vs T0|E 0.0206) and passed the floor.
- The uncommitted patch falls back to the rung the TD3 test fitted (rung 0). This is sound: verified in all four metrics files that the e = 0 pair accuracy is identical for rung0 / rung2_selected / rung2_L3 (the fine-tune only adds style columns). With it, all four REF points are ineligible (paired CI low -0.027 to -0.037 < -0.02), so the winner stays T0|E. Outcome unchanged; logic was wrong.
- Fix: commit the patch; make the report fail loudly (or print the candidate) when a floor-passing candidate has `eligible is None`; add the report test in the test list below.

### M2 (MAJOR). Smoothing variant does not share seeds with its "off" model (C3-T5.2)
- `fit_candidate` (`scripts/critic_c3_td3.py`, seeds at the top of the function) keys the data and init seeds by the candidate name, so 'T0|E+smooth' gets different init, batch order and guard draws from 'T0|E'. C3-T5.2 requires them bit-identical so that on/off differ only by the noise.
- Effect: the reported on-minus-off (-0.0052, CI [-0.0091, -0.0014]) mixes smoothing with a different init draw per run. The decision ("off") is the default and stands, but the "smoothing hurts" reading is not clean.
- Fix: seed with the base name (`name.split('+')[0]`) for '+smooth'; keep name-keyed seeds for ensemble members.

### m1 (MINOR). Tie default switch breaks every resume and contradicts the frozen bars
- Verified: with `ACTIVATION_TIE_DEFAULT = 'relu'`, `BARS_C3['selection']['rule']` changes, so `write_bars` raises "bars.json differs" on any non-report resume of T0, sweep, T3, REF, T1, T2 or td3 (all bars.json say silu_ln). The report path is unaffected and the current pool has no ReLU/SiLU tie, so no result changes.
- Fix: state in the results document that 0d.2 supersedes the tie line in the frozen bars.json; if a resume is needed, compare bars without the tie clause or record the override in config.json.

### m2 (MINOR). Tie-break treats a missing parameter count as 0
- `report()`, winner line: `res[n].get('n_params') or 0` makes a candidate whose fit json is missing the smallest model, so it wins every tie. All counts are present in the current run (verified), so no effect now. Fix: treat None as infinity or raise.

### m3 (MINOR). Random-direction control is a random walk
- `ascend(direction='random')` draws a new direction at every step. Path length matches the candidate, but displacement grows like 0.05*sqrt(n), not 0.05*n. Random moves lose referee gain here (about -0.008), so a straight random direction would lose more and the floor is, if anything, conservative. Fix: draw one direction per context, or document the walk next to S3-D5.

### m4 (MINOR). Bootstrap treats the 10 runs as independent strata
- Each person is a context person in 5 of the 10 runs (verified), but `strat_boot` resamples persons independently within each run, so the CI is somewhat too narrow. This follows the R9.7 wording; the architect may prefer resampling persons once across runs.

### m5 (MINOR). Segment-response standardisation on held-out rows (the "Mean of empty slice" warning)
- The warning at `c3_segment.py` lines 147/152-153 is harmless for training: it fires when no training lap of a (game, layout) has a value in a segment column, and training rows cannot use such a column.
- It is not harmless for held-out response accuracy. The fallbacks (mean 0, sd 1) leave the held-out value in raw units. Verified on F_person r0 fold 3:
  - F1 2020 Hungary: three held-out laps keep raw values up to 315 (speed);
  - keys with a single training lap (sd 0 -> 1): Brazil, Monaco, Russia F1 2020, raw deviations up to 51;
  - near-zero training sd (throttle pinned at 1.0, brake near 0) gives standardised values up to |66| on held-out laps (fold 0: 46-280 entries above |20| per fold).
- Model and prior both predict near 0 there, so the paired model-vs-prior comparison is roughly unbiased, but absolute response MAE is inflated and noisy. T3 is not adopted (R10.5 fails), so no decision changes.
- Fix: mask held-out entries whose (key, segment, family) has fewer than 2 training values or a training sd below a per-family floor; silence the warning explicitly.

### m6 (MINOR). T3 bundle at the delivered query game gets no segment geometry
- `C3Bundle.critic(track, source=None)` builds the key only when a source is given, so the uniform-g query falls back to the position-only context. T3 is not critic 2 (R10.5 fails in both rounds, verified), so no effect now. Fix if T3 is ever used at OCD/AC: choose the context for uniform g explicitly (for example the F1 25/26 gate group for current layouts, F1 2020 for `spain_pre2023`).

### m7 (MINOR). Provenance gaps
- The sweep config records no git provenance. T0 and T3 were launched on an uncommitted tree (dirty at 11ad955). Both are reproducible from committed code (see Determinism).
- Bundles record the code digest but not the git commit.
- The TD3 digest does not include `critic_c3_sweep.py` or `critic_c3_t3.py` (both imported). Low risk, because the spec dicts are in the job hash.

### m8 (MINOR). Hard-rule test details
- The unit hard-rule tests use lifted random inits, not trained rows. The trained-model check is done at run time instead (all 200 TD3 fits pass, minimum mean |dq/dp_k| 6.7e-05 on T0|T; bundles refuse to save on failure).
- The `p.shape[-1] == len(KNOB_ORDER)` assertion only checks the test's own input.
- R11's required "groups partition KNOB_ORDER" test is missing. Verified instead: all 175 recorded groupings in T0/T2 jobs partition the 15 knobs, and 200 random PCA groupings (with a constant knob) partition.
- R15 checks Q1 only, which is fine for TD3; twin 1 is unchecked.

## Checks that passed

1. **Hard rule.** Every architecture takes p (..., 15) at the first layer: C2 groups, C2 full, fused, deep groups, the TD3 paper and code points, T3 setup tower, TwinCritic. Normalisation is the C2 one everywhere.
   - In-memory probes (verified): a knob missing from the groups (deep and C2 group heads) and a zeroed first-layer column (fused) both make the test's assertion fail with gradient 0 on that knob. The TD3-paper point stays connected through the layer-2 re-injection (expected). The T3 track-only ablation has no p gradient.
2. **Leakage.**
   - Folds: F_cell (game, driver, layout), F_person and F_hash, all disjoint on their key in every repeat and fold (verified). All runs use byte-identical folds.json.
   - Round T: `folds_T == folds_E[T]` is asserted at launch.
   - TD3 halves: disjoint by person; each person is in A exactly 5 of 10 times; round-T candidates train on A ∩ T only (verified).
   - Referees are fitted on B only (nuisance-only residuals, scaler on B), validated on A pairs.
   - In fold: nuisance encoders, track scaler, style transform, PCA W, groups and segment medians/priors.
   - The placebo permutation touches training rows only.
   - Segment-context geometry is standardised over all layouts. It is label-free track geometry, so this is not a leak.
3. **TD3 alignment (0c, C3-T1..T7).**
   - `forward(state, action) -> (q1, q2)`, `Q1` = twin 0, `q_min`; separate init seeds per twin, one shared data stream (split, order, guard, noise); loss = sum over twins of MSE + own nuisance + guard; one weight decay and one stopping epoch per pair. The joint-vs-separate test holds to 1e-6.
   - Paper layout: (s+a -> 400), p concatenated after the first activation, (415 -> 300), (300 -> 1); 135,501 parameters. Code layout: 72,705.
   - Reference points: PyTorch default init, weight-decay grid (0,), Adam lr 1e-3, batch 256, no gradient clipping.
   - The ascent uses Q1; q_min is secondary.
4. **Capacity sweep, one-SE rule.**
   - Implemented as C3-R7.3: paired person-cluster SE versus the best R2 size, plus a pair co-condition on round E; smallest parameter count wins.
   - Selected sizes match `sweep_report.json` and the T1/T2 run configs: T1 E w16_d1 (433), T1 T w256_d2 (72,705), T2 E w32_d1 (2,020), T2 T w16_d1 (1,012), T3 w64_d3.
   - All four grids complete (15 sizes x 5 folds each).
   - Descriptive note: T1|T is picked on a noisy held-out R2 (sizes range -0.035 to 0.067, SE about 0.03), and its best epochs are 3-11.
5. **TD3 test and selection.**
   - Step 0.05 on the normalised gradient; projection to [-1, 1]; freeze when the next step has K_b < 0, leaves D* (p95 of leave-one-out distances per (game, layout), pooled within game below 20 unique setups) or has a zero/NaN gradient.
   - Controls: random, lookup on A setups by Q1, placebo. Referee gate CI low > 0.5. Bootstrap by person with runs as strata.
   - Eligibility: paired CI low > -0.02. Ties: CI includes 0 -> parameter count -> trial order -> activation.
   - Winner T0|E re-derived from the report numbers (pool T0|E, T2|E; T2|E ties and is larger).
   - Referees are weak: GBT stops at 20-40 of 300 iterations; runs 0, 5 and 9 have no qualifying referee and drop out of the primary; the qualifying set differs by run. That is per spec, but it should be said in the results.
6. **Determinism and resume** (verified by re-running stored jobs with the current code; every stored array matched to 0.0 maximum absolute difference):
   - three sweep jobs computed before the 15:06 pinned resume (T1 T w256_d2 f0 and w256_d3 f1, the two sizes that decide the T1|T line; REF paper ReLU f3);
   - T0 T main F_person r1 f0 (all 32 arrays, including the later fill keys);
   - T0 E placebo f0;
   - T3 T main F_cell r0 f0 and T3 T placebo f1.
   So the pinned digest, the older T0 digest (before the c3_models change) and the dirty-tree launches did not change any result. The TD3 run's three resumes all had the launch digest (no code change).
7. **NaN safety.** Ascent freezes on NaN or zero gradients. The bootstrap counts finite values only. Lookup NaN where A has no setup of the layout (the warning at `critic_c3_td3.py` report is harmless). kNN NaN only for a game absent from B (cannot happen: contexts are B rows).

## Tests that should exist (coder adds)
1. `test_td3_report_eligibility_and_ties`: synthetic run directory with stored ascent arrays for T0|E, T2|E and a REF point whose metrics say `delivered: 'pending'`. Assert the REF eligibility comes from its fitted rung (not None); a floor-passing candidate with `eligible None` raises or warns; ties go to the smaller parameter count, then trial order, then the configured activation; a candidate with a missing parameter count never wins a tie.
2. `test_centred_groups_partition_knob_order`: centred groups on synthetic rows with a constant knob and a one-row game -> sorted union == range(15), no overlap.
3. `test_placebo_p_train_path`: `pretrain_twins(p_train=P)` -> support box and refit use P; predictions use real p; `strata_shuffle` permutes only training rows within (game, layout).
4. `test_ascent_freezes_on_infeasible`: patch `knob_feasibility` negative beyond a threshold -> no context passes it; steps stop there.
5. `test_smoothing_variant_shares_seeds` (after M2): data/init seeds of 'X+smooth' equal those of 'X'.
6. `test_seg_inputs_masks_unstandardisable_heldout`: a held-out lap in a (key, segment) with 0 or 1 training values gets NaN responses, not raw units.
7. `test_placebo_guard_off_at_chance` (slow, optional): the T0 placebo on the synthetic fixture with the guard off scores pair accuracy near 0.5.
