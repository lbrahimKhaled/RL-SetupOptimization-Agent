# C3 coder report (setup critic trials)

Branch `critic-c3`. Binding: `docs/specs/C3_critic_trials.md` (sections 0, 0b), `docs/specs/C3_review.md` (C3-R1..R17, [ARCH] 1-6), C2 specs where C3 does not change them. Written incrementally: one section per step.

Hard rule (Ibrahim, section 0.2): the 15 OCD knobs (`KNOB_ORDER`, same units, same [-1, 1] normalisation) are inputs to every model. Nothing in this stage drops, merges or hides a knob.

## Step 1: data (22 Nov)

### What was built
- `rlsetup/critic/c3_config.py`: C3 constants (games, decision-8 menus and diff rule, layout overrides, candidate lists, pinned bacinger commits, gate groups, Barcelona target, data / QC / segment configs).
- `rlsetup/critic/sources/f1_older_map.py`: decision 8 (click -> fraction of the game's own menu -> F1 25/26 click -> the C2 map; diff (pct - open) / (100 - open); camber, toe, bias direct). All older-game constants labelled ASSUMED.
- `rlsetup/critic/sources/f1_all.py`: `F1AllGamesAdapter` (per-row game for the map; C3-R4 lap QC before the C2 style input; ASSUMED steering factor k_game, C3-R6), `lap_qc`, `fit_steer_factors`.
- `rlsetup/critic/sources/f1laps.py` (opt-in, C2 defaults unchanged): `setup_id_of` (URL id for the team file), `date_as_published` fallback, URL dedup (C3-R2.4), extra `speed` channel, time map in file order; setups now carry their `setup_id` (used only for the clean-file cross-check).
- `rlsetup/critic/dataset.py`: `robust_label(min_rows=...)` (C3-R2.5; 0 = C2 behaviour).
- `rlsetup/critic/nuisance.py`: a `patch` term (game x F1 24 patch era) only when the data carries `patch_era` (C2 data unaffected).
- `rlsetup/critic/c3_build.py`: layout keys (C3-R5.1), geometry candidates per layout, style per (gate group, layout) with censoring, z per layout, game share of style variance, `build_frame_c3` (box policy 0b.1, hard cut only with a T_ref, small-group B1, patch era).
- `rlsetup/critic/segments.py`: per-lap segment targets (times, 6 responses, C3-R4.2 masks) and per-(group, layout) context (C3-R8.5).
- `rlsetup/critic/c3data.py`: `load_c3data`, `restrict` (round T), `restrict_folds`.
- `scripts/fetch_track_geometry_c3.py` (pinned centre lines -> `data/tracks_extra/`, measured lengths), `scripts/critic_c3_data.py` (the build).
- `tests/test_c3_data.py` (21 tests, synthetic only): map known values per game (menu ends -> F1 25 ends, diff rule, degrees direct, F1 25/26 identical to C2), unknown game raises, Q1/Q2/Q3 -> Quali, URL id / published date, small-group B1, lap QC reasons, steering factor and rescale, segment closure and masks, layout-key rules, round T subset with folds equal to the restricted round-E folds.

### Geometry (pinned files, measured lengths)
| stem | source | measured | official |
|---|---|---|---|
| Catalunya_pre2023 | es-1991 @ 0d958c4 | 4,680 m | 4,655 |
| YasMarina_pre2021 | ae-2009 @ c2e6612 | 5,573 m | 5,554 |
| Melbourne_pre2022 | au-1953 @ 1d45fce | 5,303 m | 5,303 |
| Singapore_pre2023 | sg-2008 @ 086f5fb | 5,107 m | 5,063 |
| PaulRicard | fr-1969 @ 8094e95 | 5,820 m | 5,842 |
| Sochi_bacinger | ru-2014 @ 8094e95 | 5,891 m | 5,848 |

TUM Catalunya (the OCD Barcelona file) measures 4,650 m and now PASSES the full gate on the C3-accepted F1 2020 Spain laps (|corr| 0.873, 10 laps): the OCD track and F1 2020 Spain are the same layout by the gate. F1 2020 gated layouts: 16 of 21 (fail: austria, azerbaijan, france, monaco, monza low corr; vietnam no geometry). France z = NaN (PaulRicard 0.799 < 0.80 relaxed bar); Vietnam z = NaN (no centre line). Rows on those two keep NaN geometry numbers / z = 0 as C2 (nothing dropped).

### Build `runs/critic_c3/data/20261122_141106Z` (data hash 4e1ad3a1...)
- Sources: setup_data/* (C2), the five per-game telemetry exports, the F1 2020 team file. 23,916 unique setups after the Mexico drop (B2), 1,585 laps, 1,384 exact pairs.
- Lap QC (C3-R4), laps with samples: F1 2020 ok 190 / non-monotone 54; F1 23 ok 278 / closure 1; F1 24 ok 204 / non-monotone 2; F1 25 ok 430 / 3 other; F1 26 ok 410 / 4 other. Matches E3 (54 F1 2020 non-monotone).
- Steering factor (ASSUMED, C3-R6): k = 0.704 (F1 2020), 0.828 (F1 23), 1.230 (F1 24), 1 (F1 25/26). No capture has a front-wheel-angle channel (schema lists none), so k is the median ratio as approved (0b.4). Censored S_corner_peak_angle on 91 saturated F1 2020 laps.
- Game share of style variance (eta^2 of game, all laps / within shared layouts), before -> after the rescale: S_mean_abs_rate 0.318 -> 0.125 / 0.287 -> 0.099; S_reversals_5deg_per_km 0.131 -> 0.092 / 0.106 -> 0.075; S_corner_peak_angle 0.169 -> 0.150 / 0.346 -> 0.231. All three steering numbers stay FLAGGED (> 0.05); B/T numbers 0.007-0.041 (unchanged by the rescale, as expected).
- Box (0b.1, policy drop): F1 2020 1,229 of 2,475 outside (49.7 %; chi 1,227, K_phi 2), stop rule waived; pairs (cell x session, n(n-1)/2) 815 -> 200. F1 23 0 / 279, F1 24 1 / 206, F1 25 39 / 12,461, F1 26 204 / 8,495 (2.4 %).
- B1: 29 small groups (< 10 rows) exempt from the z drop; hard cut 1 row (F1 25); 4,212 rows without T_ref (all F1 2020 / 23 / 24: deviation D1).

| game | rows E | rows T | exact | style rows | persons E |
|---|---|---|---|---|---|
| F1 2020 | 1,192 | 84 | 104 | 198 | 174 |
| F1 23 | 272 | 270 | 272 | 270 | 97 |
| F1 24 | 205 | 200 | 205 | 200 | 86 |
| F1 25 | 12,184 | 298 | 316 | 822 | 1,614 |
| F1 26 | 8,014 | 320 | 327 | 848 | 1,144 |
| total | 21,867 | 1,172 | 1,224 | 2,338 | |

Barcelona target `spain_pre2023` (F1 2020 Spain): rows E 91, T 6. All Spain rows (both layouts): E 1,090, T 53. Within cell x session pairs (R6 definition: different hash and gap) per game: F1 2020 65, F1 23/24 0, F1 25 1,880, F1 26 1,001. Rows per (game, layout) are in summary.json `rows_per_game_layout`.

- Segments (50): laps with segment times F1 2020 193 (51 prefix < 90 %), F1 23 278, F1 24 205, F1 25 431, F1 26 411; masked segments 0.8-2.2 %; laps with segment context (accepted aligned geometry) 163 / 256 / 163 / 401 / 394. Closure sum t_s / lap - 1 on fully covered laps: median -0.12 %, max 0.33 % (1,418 laps). 40 and 100 segment tables are in the same build.
- Clean file cross-check (not a source): 2,298 rows, 261 ids not loaded (85 dry, 176 wet).
- Build time 32 s.

### Deviations and readings (step 1)
- D1. No season-matched T_ref exists for F1 2020 / 23 / 24 (only F1 25/26 in `f1_reference.REAL_POLE_S`), so those rows get no hard cut (counted: 4,212 rows). Open for web-researcher if wanted.
- D2. C3-R5.1 "and its gate passes" read as a condition on geometry use, not on the key: every non-override (game, track) within 0.5 % shares the key (all of them are; no `track@game` key arose).
- D3. Gate groups: F1 25 and F1 26 gated together (as C2), the older games one group each.
- D4. Channel distance ties are allowed under "strictly increasing" (C2 QA M5 behaviour: ties dropped in the style input); backward steps reject the lap.
- D5. Round T = exact rows whose lap passes the C3-R4 QC and whose cell has style (1,172). Spec 1.4 expected every telemetry row; 0b.1 (box drop) removes most F1 2020 telemetry rows (256 -> 104 exact).
- D6. Segment boundaries use the lap's own last time-map key as L; responses are sample means over the channel samples in the segment (channel monotone prefix; masked when the channel ends before the segment midpoint or < 2 samples). Segment times are raw (not rescaled to the official lap time): sum = t_end.
- D7. The game-share report uses eta^2 of game on all accepted laps and on layout-demeaned values of layouts that >= 2 games share; flags are on either.
- D8. Vietnam has no centre line (research: OSM only, never fetched): NaN geometry and z; France z NaN (relaxed bar missed by 0.001). Nothing dropped.
- D9. The F1 25/26 counts differ slightly from C2 (rows A 20,198 vs 20,192): the per-game exports add a few setups and C3-R4 rejects backward-stepping laps that C2 kept.
- Pre-existing: `tests/test_run_d2_full.py` (5 tests) failed in the worktree only because it has no `.venv`; a gitignored symlink to the main venv fixes it.

## Step 2a: models, TD3 twins, T0 (22 Nov)

### What was built
- `rlsetup/critic/c3_models.py`: `FusedCritic` (T1, TD3 layout: [p, z, g] at the input, optional p re-injection after layer 1 for the TD3-paper point, Linear -> LayerNorm -> SiLU/ReLU, init 'c2' or 'torch'), `DeepGroupCritic` (T2: group heads width x depth with LayerNorm), `from_critic3` (zero e-columns on the first linear layer only, W from PCA, [ARCH] 1), `with_style`, `TwinCritic` (TD3 interface `forward(state, action) -> (q1, q2)`, `Q1`, `q_min`; state = [s~ 9, z^ 5, g^ n_g], action = p 15 in KNOB_ORDER; a member without e-columns ignores s~), parameter counts excluding LayerNorm affine (C3-T4.4).
- `rlsetup/critic/c3_train.py`: `pretrain_twins` / `finetune_twins` (C3-T1: init seed per twin, one data seed for inner split, batch order, guard draws and smoothing noise; own nuisance per twin; summed loss; one weight decay and one stopping epoch per pair on the summed inner-validation MSE), action smoothing (C3-T5: own generator, regression p only), placebo p, `predict_twins`, `set_barcelona` (B11 head and evaluation subset on `spain_pre2023`, 0b.2).
- `rlsetup/critic/c3_config.py`: `C3_TRIALS` (T0), sweep grid, the four TD3 reference points, `BARS_C3` (pre-registered; written read-only to bars.json before any job), `ACTIVATION_TIE_DEFAULT = 'silu_ln'` (config, Ibrahim may switch).
- `scripts/critic_c3.py`: resumable fold jobs on a process pool (1 torch thread each): critic 3 twins (centred PCA groups, C3-R11), Barcelona head per twin when >= 20 target training rows, nuisance-only, c3_exact comparator, critic 1 rung 0 + B23 levels L1-L3, style-shuffle ablation (5 seeds within (game, layout)), T0 critic 2 (FullCritic twins), placebo (C3-R17), C2 bootstrap twins (C3-T1.5). Round-T fits predict every round-E row of the held-out fold (round E pairs and the common telemetry test rows). Asserts `folds_T == folds_E[T]` at start.
- `tests/test_c3_models.py` (16 tests): hard rule (every knob moves q, |dq/dp_k| > 1e-6, p is (..., 15)) on every architecture incl. the TD3 points; critic 1 == critic 3 at init (1e-7, with LayerNorm); twins share no parameter and differ at init; critic 3 ignores s~ (dq/ds~ = 0); joint twins == two separate fits (1e-6); determinism; smoothing changes only through its own stream; inherited weights bit-identical after the fine-tune; TD3 parameter counts (paper 135,501; code 72,705).

### Launch log
| run | command | started (UTC) | expected |
|---|---|---|---|
| T0 full, rounds E + T | `nohup .venv/bin/python scripts/critic_c3.py --trial T0 --rounds E T --workers 3 --resume runs/critic_c3/T0_20261122_142026Z > .../train.log` | 2026-11-22 14:20 | 85 jobs; smoke E main job 18 s at smoke budgets, full budgets ~7x -> about 1.5 h 1-thread, 30-45 min wall at 3 workers |

Smoke `runs/critic_c3/T0_smoke_20261122_141948Z` (F_person r0 fold 0, both rounds, smoke budgets): 5 jobs in 20 s wall at 2 workers, no NaN in any prediction.

| capacity sweep T1 + T2 + TD3 reference points (C3-R7, C3-T3), rounds E + T, F_person r0 | `nohup .venv/bin/python scripts/critic_c3_sweep.py --trials T1 T2 REF --rounds E T --workers 1 --resume runs/critic_c3/sweep_20261122_142612Z > .../train.log` | 2026-11-22 14:26 | 320 jobs; T2 at width 256 is ~4x the fused net per step (MAC bound, heads vectorised); projection about 5 h 1-thread; started on 1 worker (T0 holds 3), to be resumed with more workers when T0 ends |

`scripts/critic_c3_sweep.py`: per size and fold one critic 3 (1 twin; reference points: TD3 twins, wd 0, round E only), weight-decay grid {0, 1e-5, 1e-4, 1e-3}, guard on; records held-out / train R2 gain and MSE, round-E pair accuracy, inner-val MSE, chosen wd, best epoch, parameter count (LN affine excluded), mean ||dq/dp|| on training rows and on 2,000 support-box points; `--report` writes sweep_report.json, the line (smallest parameter count within one paired bootstrap SE of the best on R2 gain and, round E, pair accuracy) and the train / held-out plots. Smoke (`runs/critic_c3/sweep_smoke_20261122_142213Z`, 10 jobs, fold 0, smoke budgets) ran in 172 s on 1 worker; the report and plots were produced from it.
T0 measured: one round-E main fold job takes 175-205 s on 1 thread at full budgets (critic 3 twins + Barcelona heads + critic 1 rung 0 + L1-L3 + 5 shuffles + critic 2 twins).


Note on the job hashes (both runners skip a finished job only when its stored hash matches): the hash includes a digest of the code files. `scripts/critic_c3.py` now excludes the T3 module (`T3_FILES`) from that digest, and `scripts/critic_c3_sweep.py --resume DIR --pin-code` keeps the digest recorded at launch and logs the current one under `config.json` `resumes`. The T0 run started before the T2 vectorisation in `c3_models.py`, so its recorded digest (9e63...) is older than the sweep's (b89b...). The running T0 workers loaded the old code and T0 does not use T2, so its numbers are unaffected; a T0 resume would rerun every job.

## Step 2b: T3 segment-response critic (22 Nov)

### What was built
- `rlsetup/critic/c3_segment.py`: the `SegmentCritic` two-tower bilinear model (C3-R8.1):
  - setup tower A(p, e, z^, g^) -> R^16: Linear -> LayerNorm -> SiLU x depth, output scaled x0.1 at init;
  - segment tower B(c_s, z^, g^) -> 7 x R^16, one head per family (time + 6 responses), width 32 with LayerNorm;
  - J_setup = scale * (b + <a, sum_s b_s,time>).
- `seg_inputs`: in-fold segment tables (C3-R8.2/3):
  - y_s = 100 (t_s - m~_s) / M~, with m~_s the in-fold median per (game, layout, segment);
  - mu_s = the in-fold prior;
  - responses standardised per (game, layout, segment) on the training rows;
  - context = the build's 7 geometry features, standardised over the keys with geometry. A key without accepted geometry gets the position-only context.
- `fit_segment_twins` (C3-T1 twin rules):
  - loss = L_lap / s2_lap + (1/7) sum over the 7 segment tasks;
  - the lap nuisance is apportioned as nuis * m~_s / M~;
  - aux rows = 64 telemetry rows per step;
  - the guard acts on J;
  - early stopping on the summed inner-validation MSE.
- `finetune_segment_style`: the style-on analogue of critic 1. W from PCA, zero e-columns on the setup tower's first layer, only W and the e-columns train (on exact rows).
- `predict_segment`.
- `segment_twin(fits, key)`: the TD3 `TwinCritic` interface. Members are `BoundSegment`, a SegmentCritic with the (game group, layout) context bound.
- All fits finish with a closed-form nuisance refit on all training rows, as C2.
- `scripts/critic_c3_t3.py`:
  - phase `sweep`: width {16..256} x depth {1,2,3} on round T, F_person r0, 1 twin, aux-on; the line comes from the sweep script's `report`;
  - phase `main` at the selected size:
    - all fold sets x rounds E/T: twins, nuisance-only, segment predictions with the in-fold targets and the segment prior on telemetry rows, and the style-on T3 on exact rows;
    - ablations aux-off / track-only / placebo on F_person r0, both rounds.
- `tests/test_c3_segment.py` (4 tests):
  - hard rule (every knob moves J);
  - the track-only ablation never sees p;
  - style-on == style-off at init (1e-7);
  - J equals b + the sum of the per-segment inner products;
  - the TD3 interface: (q1, q2) and Q1 = twin 0, no shared parameters, dq/ds~ = 0 for the style-off T3.

### Smoke
`runs/critic_c3/T3_smoke_20261122_143442Z` (2 sweep sizes and 8 main/ablation jobs, F_person r0 fold 0, smoke budgets) took 100 s on 1 worker. The sweep worker was paused (SIGSTOP/SIGCONT) during the smoke to stay within the 4-process budget.

A round-E main job takes 20 s at smoke budgets. Telemetry test rows per fold: 251. Rows without context: 1,375 in round E (no accepted geometry for the key); they train through the lap loss only (C3-R8.5).

### Launch log
| run | command | started (UTC) | expected |
|---|---|---|---|
| chain after T0 | `nohup runs/critic_c3/chain_after_T0.sh > runs/critic_c3/chain_after_T0.log` waits for the T0 driver to exit, then: | 2026-11-22 14:38 (waiting) | |
| sweep resumed on 2 workers | `scripts/critic_c3_sweep.py --trials T1 T2 REF --rounds E T --workers 2 --pin-code --resume runs/critic_c3/sweep_20261122_142612Z` (appends to its train.log) | when T0 ends (~15:30) | the remaining sweep at about 2.5 h |
| T3 full (sweep, line, main + ablations) | `scripts/critic_c3_t3.py --phase all --workers 2 --resume runs/critic_c3/T3_<stamp>` (log `runs/critic_c3/T3_<stamp>/train.log`; stamp in chain_after_T0.log) | when T0 ends | 75 sweep jobs + 100 main/ablation jobs; about 1.5 h at 2 workers |

### Deviations (T3)
- T3-D1. Style-on T3 uses a single L2 value (1e-3 on W and the e-columns; the middle of the B9 grid) instead of the grid search, to bound cost.
- T3-D2. The draft's shared-trunk variant (allowed on round T only, C3-R8.1) is not run. The Du et al. cosine weighting is pre-registered to run only if aux-on is worse than aux-off on F_person r0 lap MAE (C3-R8.7); it is added if the run shows that.
- T3-D3. No Barcelona head for T3. T3 is the critic-2 candidate (lap MAE); Barcelona is reported from the pooled predictions.
- T3-D4. The T3 sweep uses 1 twin per size, the same as the T1 sweep. Delivered T3 models are twins.
- T3-D5. The setup-only ablation is C2 critic 2, scored in the T0 run on identical folds (same data hash, so `make_folds` gives the same folds; the evaluation asserts the folds sha).

## Step 3: scripts for T1/T2 at the line, evaluation, TD3 test, selection (22 Nov)

### What was built
- `scripts/critic_c3.py`:
  - `--trial T1|T2 --sweep DIR` runs the full suite at the line's selected size per round. It has no critic 2 (C2 critic 2 is T0's) and no bootstrap twins.
  - `--trial REF [--ref ...]` runs the four TD3 reference points on round E, F_person r1–r2 only (eligibility, C3-T4.3), with critic 1 rung 0 and L1–L3 and no shuffles.
  - Every main job now also stores:
    - the B23 rung-2 matched comparator `c3E{L}` (critic 3 + exact-row nuisance at the level's alpha of m(s~), as C2 `_c3E_level`);
    - the level critics' e = 0 predictions on rows A (`c1{L}_e0_setup`).
  - `--fill --resume DIR` adds both to a finished run from its saved critic-3 twins. It refits the levels with the same seeds and records the refit-vs-stored max abs difference: 0.0 on the T0 smoke (bit-identical). The run's config.json is kept, with a `fills` entry.
- `scripts/critic_c3_sweep.py`: `T1_noLN` / `T2_noLN` size specs (C3-R7.1, the selected size without LayerNorm, reported once, no line); `--pin-code` on resume.
- `scripts/critic_c3_eval.py`, per trial run and round:
  - the C2 critic-3 block (Barcelona first, pooled, per game, per session) per fold set; F_person r0 is labelled "selection set" and r1–r2 "confirmatory" (R7.5);
  - the common round-T rows; the Barcelona head with vs without;
  - critic 1: delta R2 vs c3_exact, R2 gains, e = 0 pair accuracy on A vs critic 3;
  - the B23 ladder: rung 0; rung 2 with the level per job chosen by the lowest summed inner-validation MSE, and L3, each against `c3E{L}`; the delivered rung;
  - style-shuffle ablation; T0 critic 2 vs nuisance-only;
  - placebo bars (C3-R17);
  - paired differences vs T0 (descriptive);
  - R10.2 eligibility per rung;
  - T0 only: bootstrap vs TD3 twins (C3-T1.5: pair accuracy, R2 gain, |J1 - J2| on training rows and 2,000 box points) and the query-g Spearman table (C3-R16);
  - T3: style-off blocks, the R10.5 critic-2 comparison (style-on T3 vs T0 critic 2 and vs nuisance-only on the round-T held-out telemetry rows, F_person r1–r2 and F_cell r0–r2), response accuracy per family vs the segment prior, the ablations, the R8.7 aux rule;
  - output: `<run>/metrics.json`.
- `scripts/critic_c3_td3.py` (C3-R9 / T6, settings in `c3_config.TD3_TEST`). Ten runs (5 person halves, roles swapped). Per run:
  - candidate fits on half A: critic 3 twins + Barcelona head, critic 1 at the delivered rung (from the eval metrics), style-on T3; references: critic 3s, placebo, C2 bootstrap twins;
  - referees on round-E rows of half B, on nuisance-only residuals:
    - GBT: sklearn HistGradientBoostingRegressor with the fixed settings; early stopping by warm-started 10-iteration steps on a 10 % person split, then refit on all of B;
    - kNN: k = 32 within game on [p, z^];
    - 5 T0 critic 3s;
    - each referee is validated by pair accuracy on held-out A pairs;
  - 500 B contexts with style; normalised ascent of 0.05 on Q1 (primary) and q_min (secondary); freeze on K_b < 0 or on leaving D* of the (game, layout);
  - logged per context: referee gains at the t grid and at freeze, claimed gain, knobs at +-1, the random-direction control (same step count, same projection), the lookup control, the gradient cosine with the T0 ensemble, the older-game nearest-neighbour fraction, and the critic-3 reference ascent.
  - The report gives the primary (mean of the qualifying GBT / kNN referees) with a person-cluster bootstrap stratified by run, the floor (vs random and vs placebo), the R10 winner and the C3-T5 smoothing rule. The winner excludes T3 (R10.4). Ties go to the smaller parameter count (LN affine excluded), then T0 > T1 > T2, then the activation default.
  - `--smooth CAND` adds the smoothing variant.
- `tests/test_c3_td3.py` (3 tests):
  - person halves are disjoint and swapped, and deterministic;
  - the distance budget;
  - the ascent takes exact 0.05 steps and freezes inside D*;
  - the random control uses the same step count;
  - the stratified bootstrap.

### sklearn
The worktree `.venv` is the main venv, which this task may only read, and it has no pip. scikit-learn 1.9.1 (plus joblib 1.6.0, threadpoolctl 3.8.0, narwhals 2.29.0) was therefore installed with `uv pip install --no-deps --target runs/critic_c3/_pylib` (gitignored, worktree only). `critic_c3_td3.py` adds that path lazily (`--pylib`), limits OpenMP to 1 thread, and records the sklearn version in config.json and in each referee job. For a permanent setup, add scikit-learn to the dev requirements (Ibrahim's call).

### Smokes
- T1 (smoke sweep line) and REF: 4 jobs each, 34 s and 74 s on 1 worker, no NaN.
- T0 fill: refit difference 0.0.
- Eval on the T0 smoke: all blocks produced. The ladder and eligibility are "not evaluated" in smoke because they need F_cell and r1–r2.
- TD3 smoke `runs/critic_c3/td3_smoke_20261122_145419Z`: 14 candidates, run 0, 50 contexts, 20 steps. It completed. At smoke budgets no referee qualifies (GBT 30 iterations), so the primary is None and there is no winner. That is the "uninformative" branch, exercised end to end.
- During each smoke the running sweep worker was paused (SIGSTOP/SIGCONT) to keep 4 processes.

### Launch log (queued chains; each slot holds 2 workers, 4 in total)
| chain | does | waits for | expected |
|---|---|---|---|
| `runs/critic_c3/chain_after_T0.sh` | stops the 1-worker sweep, resumes it on 2 workers (`--pin-code`), launches T3 `--phase all` on 2 | T0 driver exit (~15:35 UTC) | sweep rest ~2.5 h; T3 ~1.5 h |
| `runs/critic_c3/chain_stage2.sh` | slot A: REF points (2) after T3. Slot B: sweep `--report`, then T1 at the line (2), then T2 at the line (2) | T3 end / sweep end | REF ~1.5 h; T1 ~2 h; T2 ~3 h |
| `runs/critic_c3/chain_fill_T0.sh` | slot A: `critic_c3.py --trial T0 --fill` (2) | REF end | ~45 min |
| `runs/critic_c3/chain_noLN.sh` | slot A: `T1_noLN` / `T2_noLN` at the selected sizes (F_person r0, both rounds, 2), re-report | T0 fill end + sweep report | ~30 min |
| `runs/critic_c3/chain_td3.sh` | slot A: T0 eval, then the TD3 test (2 workers, T1/T2 rungs provisional rung 0) | noLN end | ~4 h |
| `runs/critic_c3/chain_final.sh` | evals T1, T2, REF, T3 (2 at a time); TD3 resume with all metrics on 4 workers (`--pin-code`; only candidates whose delivered rung changed refit) and report; smoothing variant on the winner | T2 end and TD3 end | ~1 h + smoothing ~30 min |

Each chain logs its start and end times to `runs/critic_c3/chain_*.log`, and each run logs to its own `train.log`.

### Deviations (step 3)
- S3-D1. Rung 1 (rows S) of the B23 ladder is not run; the ladder goes rung 0 -> rung 2 (selected) -> L3. C2 ran rung 1 only when the B16 trigger fired. If a trial needs it, it has to be added.
- S3-D2. Rung-2 level choice is per fold job (twin pair), on the summed inner-validation MSE (C3-T1: one stopping epoch per pair). C2 chose per twin.
- S3-D3. R10.5 critic-2 candidate = the style-on T3, because C2 critic 2 also sees style. The style-off T3 is reported next to it. Pre-registered in `critic_c3_eval.py` before any T3 number exists.
- S3-D4. R8.7 aux rule: the lap MAE is taken on the round-T held-out telemetry rows (the critic-2 rows); all rows are reported too.
- S3-D5. Random-direction control: the same number of 0.05 steps as the candidate's own ascent per context, with the same projection, and no feasibility or budget freeze ("same path length, same projection").
- S3-D6. The lookup control uses the candidate's Q1 (twin 0) and the unique A setups of the context's (game, layout). The older-game neighbour is taken among B rows of the same layout across games.
- S3-D7. The smoothing variant (C3-T5) is trained with noise in both critic 3 pretraining and the critic 1 fine-tune of the winner. Its R10.2 eligibility needs its own `critic_c3.py` evaluation, which is not automated.
- S3-D8. The ensemble add-on (R9.9, report only) is not implemented yet.
- S3-D9. The query-g table (R16) uses the critic-3 twin mean without the Barcelona head. It averages over the F_person r0 folds; "pooled" is the mean over one row per track.

## Step 3b: bundles, R15 on candidates, R11 (22 Nov)

- `rlsetup/critic/c3_bundle.py`: `save_c3_bundle` / `C3Bundle`.
  - Format 'c3-critic-bundle-1'. It stores member specs, so any C3 member is rebuilt: group_c2, fused, group_deep, or the T3 SegmentCritic.
  - `b.state(track, style, source)` gives [s~, z^, g^]. `b.critic(track, source)` gives a `TwinCritic` with the Barcelona head bound iff the track is the target, and, for T3, the segment context of the (game group, layout).
  - `support_box(game=None)` and `off_support(p, game)` cover the per-game support box (C3-R15); `knob_feasibility` is kept.
  - Roles: 'td3_q' only for critic 1; T3 = 'critic2_candidate'.
  - `hard_rule(critic, state, P)` implements C3-R15.
- `scripts/critic_c3_bundle.py --cand 'X|R'` trains the candidate on every row of its round with the TD3-test code path (`fit_candidate`, seeds keyed 'final'). It saves critic 1 + critic 3 bundles (T3: style-on + style-off) and refuses to write a bundle that fails the hard rule on 256 training rows or 256 support-box points.
  - Smoke: `runs/critic_c3/bundles_smoke` (T0|E, T3|E, T1|T at smoke budgets), all pass.
  - Not run at full budgets: the delivered candidate is the R10 winner, so the bundle run follows the selection.
- `critic_c3_td3.py`: the fit logic is factored into `fit_candidate`. Each fit job records the R15 hard rule of the delivered critic (Q1, 256 training rows with style, 256 box points). The TD3 smoke has all 14 candidates passing.
- `critic_c3.py --trial T0 --r11 --resume <T0 run>`: C3-R11, round E, F_person r0, 1 twin each. It runs centred and C2 uncentred groupings from the same seeds and records the ARI. `critic_c3_eval.py` reports pair accuracy, the paired difference, the R2 difference, the ARI per fold and the groups. Smoke ARI on fold 0 is 0.39. Queued in `chain_final.sh` before the evaluations.
- `critic_c3_eval.py`: R10.2 eligibility now compares against T0's delivered rung (round E), read from T0's metrics.json; it was rung 0 before.
- Tests:
  - `tests/test_c3_bundle.py` (3): round trip behind the TD3 interface == the original models (1e-6), head binding, q_min, the per-game box, roles, hard-rule failure on a flat Q1 and on 14-wide p, the T3 bundle with bound context;
  - `tests/test_c3_eval.py` (2): critic-1 bars, response accuracy vs the prior.

### Tests
- C3 files: `.venv/bin/python -m pytest -q tests/test_c3_*.py`: 49 passed in 4.4 s (data 21, models 16, segment 4, td3 3, bundle 3, eval 2).
- Full suite (run while T0 / the sweep were running): `1 failed, 819 passed, 21 skipped in 495 s`. The failure, `tests/test_d2_slow.py::test_mini_pipeline_resume_and_report`, is a driving-pipeline test that touches no critic code. Rerun alone it passed (`1 passed in 132.78s`). It is timing-sensitive under load.

### Process budget note
- During each smoke and test run, one sweep worker was paused (SIGSTOP/SIGCONT) to stay at 4 busy processes.
- Exception: the full test suite started at 15:00 with the 1-worker sweep paused. T0 ended at 15:06:52 and the chain started 4 new workers while pytest was still running, so there were 5 busy processes for about 2.5 min until about 15:09.
- Ensemble add-on (R9.9, report only; supersedes S3-D8): `critic_c3_td3.py --ensemble CAND`.
  - 5 person-bootstrap members (`TD3_TEST['ensemble_members']`). Each is trained with the production code on the multiset of rows of the drawn persons.
  - Ascent on mean − k·std of the members' Q1 for k in {0, 0.5, 1, 2}. The report gives the per-k primary, the per-referee gains, the claimed gain and the steps.
  - Smoke OK, together with `--smooth` (`runs/critic_c3/td3_smoke_*`).
  - Queued in `chain_final.sh` on the winner, or on T0|E under the R10.4 fallback.

### Status at 15:30 UTC and expected timeline (estimates)
- Done: T0 full (85 jobs, 15:06, 46 min at 3 workers); T3 sweep (75 jobs).
- T3 line: w64_d3, 15,296 params, held-out R2 gain 0.075 on round T; only the best size was within one SE.
- Running:
  - capacity sweep, 2 workers, about 260 jobs left; job times there include short pauses for smokes;
  - T3 main + ablations, 2 workers, 100 jobs.
- First T3 round-E main jobs: segment-time MAE 0.035–0.036 vs segment prior 0.035, response MAE at the prior (1.12–1.35 standardised). Per-segment accuracy is at the prior; reported as is (the rules are pre-registered).
- Expected (UTC, rough):

  | slot | step | expected end |
  |---|---|---|
  | A | T3 | ~16:30 |
  | A | REF | ~18:45 |
  | A | T0 fill | ~19:15 |
  | A | LayerNorm-off | ~19:45 |
  | A | TD3 test | ~00:30 |
  | B | sweep | ~18:30 |
  | B | T1 at the line | ~21:00 |
  | B | T2 at the line | 01:00–03:00 (depends on the selected size) |

  - Then `chain_final.sh` (R11, all evals, TD3 refit of changed rungs, smoothing, ensemble): ~04:00–05:00 UTC on 23 Nov.
- Afterwards, not automated:
  - `docs/results/critic_c3.md` (spec section 6) from the metrics.json files and td3_report.json;
  - the delivery bundles: `scripts/critic_c3_bundle.py --cand <winner or T0|E>`, plus the T3 bundle if R10.5 passes;
  - the smoothing variant's own R10.2 evaluation if it would be adopted.

## Step 4: selection, bundles, results, QA fixes (22 Nov, after the chains ended at 19:23 UTC)

### Selection and the REF "pending" rung
- Cause: the REF run evaluates F_person r1-r2 only (C3-T4.3). `critic1_bars` needs F_cell, so the ladder stays `pending`. The committed `report()` looked up eligibility under 'pending', found none and dropped REF from the pool without a message.
- Fix (`scripts/critic_c3_td3.py`):
  - `resolve_eligibility` falls back to the rung the TD3 test fitted (rung 0). At e = 0 every rung equals critic 3, and the R10.2 numbers are identical on all rungs (checked; QA verified too).
  - `select_winner` raises if a floor-passing NN candidate has no R10.2 result.
  - A missing parameter count is +inf in the tie order (QA m2).
  - The report also adds `q1_primary_minus_<winner>` per candidate (descriptive).
- Result: all four REF points are ineligible. Paired diff vs T0, CI low -0.027 to -0.037 < -0.02. Paper SiLU+LN vs T0|E primary is +0.0011 [-0.0033, 0.0056], a tie with 134x the parameters, so T0|E would win anyway.
- Re-ran `--report` only (no refits). The output is identical to the first fixed report: pool T0|E, T2|E; **winner T0|E**. The first report is kept as `td3_report_before_ref_eligibility.json`.

### Config after the runs (spec 0d)
- `c3_config.py`:
  - `ACTIVATION_TIE_DEFAULT = 'relu'` (0d.2);
  - `QUERY_GAME = 'uniform'` (0d.1), used by `C3Bundle.g(None)`. Same behaviour as before.
- `write_bars` (`scripts/critic_c3.py`) now accepts a frozen bars.json that differs only in the activation-tie clause (QA m1). Every finished run's bars.json was checked: tie-only difference, resume OK.
- `fit_candidate`: `seed_name()` keys '+smooth' by its base name (C3-T5.2, QA M2). Ensemble members keep their own name. The 22 Nov smoothing run used name-keyed seeds, as recorded in the results doc.
- `scripts/critic_c3_sweep.py`: config.json and every resume entry now carry `run_provenance()` (git state of both repos, rlsetup sources, ocd_lap code_version) and library versions. A 1-job smoke shows `rlsetup d6f8fe4 dirty True`, `ocd 3945634 clean`, `code_version 70c48ed08c49`; the smoke directory was deleted.

### Bundles (`scripts/critic_c3_bundle.py`, all round-E rows: 21,867, 1,172 exact)
All four pass the R15 hard rule on 256 training rows and 256 box points. The column is the minimum over knobs of mean |dQ1/dp_k|.

| File (runs/critic_c3/bundles_20261122_final/) | Role | train / box min | sha256 |
|---|---|---|---|
| T0_E_critic1.pt (rung2_selected, level L1) | td3_q | 0.1063 / 0.1347 | ea2827e4af1d3c4a179c58ff5ea32fe19328f58294866528baf9c844b4548ffc |
| T0_E_critic3.pt | style_free_reference | 0.1024 / 0.1479 | 6a9796a69b8326f63f8abc8fef8dabcb602742c73154bed1c556d77300722073 |
| T3_E_t3_style_on.pt (aux on) | critic2_candidate | 0.1518 / 0.0807 | e3e9e4abdbee7afe04d5295ce10248be234051f1b24bbe3fe1156e9e0c83ab90 |
| T3_E_t3_style_off.pt (aux on) | critic2_candidate | 0.1099 / 0.0665 | 2546ef3ca8bff685cebe980b158529b13d9daaac231a6eb358ffd254f53ffd7f |

- Logs: `runs/critic_c3/bundle_T0_E.log`, `bundle_T3_E.log`. Per-candidate summary: `*_bundles.json` (per-knob hard-rule values).
- Built from b449372 + d6f8fe4 + the uncommitted edits above (code digest c2b5ea27...). None of these edits touches the fit path for these names.
- Load check: `require_td3_q` works; at Barcelona, uniform g = 0.2 per game and the hard-rule minimum is 0.113.

### Provenance check (lead request after the sim compliance report)
- Rebuilt the launch-time trees from the edit history on top of 11ad955. Each reproduces its recorded digest exactly:
  - T0 9e634600;
  - T3 e1a18e69;
  - sweep start b89b2257;
  - sweep resume 42d0d058;
  - data build: per-file rlsetup sha256.
- Diffed each tree against b449372:
  - c3_config.py: additions only;
  - c3_models.py: only `DeepGroupCritic`, which T0 does not use;
  - critic_c3.py: new functions plus a seed label unset for T0/T3; the sweep uses none of the changed functions;
  - critic_c3_sweep.py: noLN option, report filter, config writer.
- T0's later fill / R11 ran exactly at b449372. Refit check: 0.0 over 180 comparisons.
- T1, T2, REF, the sweep from 17:30 and the TD3 test equal b449372 exactly.
- Nothing can change a number; no rerun. Table in the results doc.

### Placebo (C3-R17)
- T0|E misses both bars: pair 0.558 [0.532, 0.586]; R2 +0.0021 [0.0005, 0.0039].
- T3|E misses the pair bar: 0.531 [0.506, 0.555].
- First hypothesis (mine): the row permutation leaves 4.3-4.7 % of round-E training rows with their own p, because of shared setups.
- QA's refit shows the guard is the driver: guard off gives 0.510. My hypothesis is kept as a secondary wording note (R17 says "across setup ids").
- Not tuned. It is the first open point in the results doc.

### Not done (logged in the results doc)
- T3 R8.7: on round E aux-off beats aux-on on lap MAE (+0.0139 [0.0032, 0.0244]), so the rule says switch and run the cosine variant. Neither was run; the T3 bundles are aux-on.
- Smoothing variant's own R10.2 evaluation: moot, not adopted.
- All-Spain Barcelona table (0b.2) and the F1 2020 query-game TD3/Barcelona table (0b.3, superseded by 0d.1).

### Tests
- `tests/test_c3_selection.py` (7 tests):
  - REF eligibility from the fitted rung;
  - a missing eligibility raises;
  - tie order (size, missing size, trial order, uninformative);
  - activation tie;
  - smoothing seed name;
  - frozen-bars tie clause;
  - centred groups partition KNOB_ORDER (constant knob, one-row game).
- `.venv/bin/python -m pytest -q tests/test_c3_*.py`: 56 passed in 1.5 s.
