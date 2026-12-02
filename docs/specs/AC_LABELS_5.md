# AC_LABELS_5: critic labels on the AC car, Barcelona (step 3 of the AC chain; run name placeholder `bcn_ac_labels1`)

Status: DRAFT for Ibrahim and architect review, 30 Nov 2026. Nothing implemented, no label measured. Only scratch measurements (section 2; scripts in the session scratchpad, not committed).
Labels: [F] Ibrahim's decision, [C] code read or a measurement made for this spec, [J] my judgement. Every choice that is Ibrahim's is in section 10 and is NOT made here.
Launch env: `PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1` (as `docs/specs/AC_DRIVER_4b.md`).

## 0. Given
1. Driver: SAC on the AC replica `ac_sf70h`, Barcelona, run `runs/mac/D2/bcn_ac_f4b/seed0` (spec `AC_DRIVER_4b.md`, done). Env, obs, reward, track, brake 7800 N m as in that run.
2. Setup space: the 15 AC knobs (`rlsetup/ac/knobs.py`), baseline `data/ac/setups/bcn_f1_best_ac.ini` (QSS 87.514 s on Track.path, 82.861 s on the IQP line). Hard rule: no knob outside setup.ini MIN..MAX or off its click grid, ever; sampled values are snapped.
3. Metric: fastest lap [F, A3 closed 27 Nov under it]. Chain after this step: critic (C3-style) -> setup agent <-> driver <-> critic loop -> comparison vs CMA-ES / TuRBO at the same driver-lap budget.

## 1. Goal and what carries over
- Goal: a table `setup -> driven fastest lap, reliability, QSS` for several hundred AC setups, measured with one pinned driver checkpoint, to train and test the critic (step 4) on held-out setups, and cheap enough to re-measure when the driver changes.
- From the non-AC work (read on branches `a2-pilot`, `critic-c3`; not in this working tree): A2 label = mean of 7 clean stochastic laps, no label if < 7 clean in 30, QSS lap kept as a second label (`docs/results/a2_round2.md`); QSS head helped ranking (Spearman 0.81 vs 0.72); A2 groups (controls, actor, lookup, random, one-knob) -> blocks G/L/A below; A3 reserved seeds 900-909 for the final evaluation and moved the headline to the fastest lap (`docs/specs/A3_single_track_final.md` §0 item 7). C3 trained on human game setups (21,867 rows) and is not label data for this car.
- Lesson kept: F1-car A2 found QSS lap and driven lap barely correlated (rho 0.08), and far setups were "undrivable" frozen (aero 0.40: most of the gap was the driver, not the car). The AC labels must show how much of that repeats.

## 2. Measured for this spec [C] (AC car, `bcn_f1_best_ac`, scratch scripts)
- **Frozen eval cost**: `eval_wall_s` in `bcn_ac_f4b/seed0/evals.jsonl` = 1 deterministic 6-lap episode + 10 stochastic 1-lap episodes + Q-vs-MC, one process. The six evals with 5 flying laps at 3.5M-4.0M: 28.8, 26.6, 24.6, 25.8, 25.9, 25.8 s (mean 26.3); `reeval_fresh_900.json` 25.7 s. The label eval drops Q-vs-MC, so about 26 s is an upper bound. Det episode = 13,088 decisions (6 laps).
- **QSS**: `rlsetup/ac/qss.lap_time` on Track.path 0.5 s per setup (baseline 87.514 s, reproduces §1 of 4b; four random neighbours 87.58-90.70 s). Ground gate: 0.01 s per setup.
- **Ground gate vs the sampling box** (O4, 85 m/s hold): 128 scrambled Sobol points over the whole box: 119 pass (93 %); dynamic front height -7.7..52 mm (median 15.5), rear 19.8..105 mm. Random neighbours of the baseline (clipped, snapped), norm 0.29 / 0.58 / 0.97 in the [-1, 1]^15 box: 64/64, 63/64, 56/64 pass. The baseline passes with front +3.4 mm only (rear +57.7).
- **The baseline sits on the box edge in 3 knobs** (normalised: front spring -1.00 = 40 N/mm, both camber items +1.00 = 0 deg, the box top; `knobs.py`). A box around it is clipped there (half-boxes).
- **Det policy fragility**: of 42 in-loop evals, 15 had >= 2 flying laps (8 of 21 from 2.0M on); the six evals 3.5M-4.0M all 5/5. 20 of 21 evals from 2.0M had >= 7/10 clean stochastic laps. So a det-based label will be missing more often than a stochastic one once the setup moves.
- **Checkpoint mismatch to settle first (Q5)**: the fresh re-eval (seeds 900-909: det fastest 86.589 s, 9/10 clean, gap 1.045) was run on the step-2.2M best (its det laps equal the 2.2M row of evals.jsonl to all digits; copy `best_bcn_ac_3M_passed.zip`, 01:30). `checkpoints/best_bcn_ac.zip` (sha256 d048e610...ddb1) is the later step-4.0M best (`status.json`: det fastest 86.472 s, gap 1.0436, 10/10 in-loop), with no fresh-seed re-eval yet.

## 3. Setups to sample
Space: `x` in [-1, 1]^15 as `ACSetup.to_normalized` (springs linear in Hz, the rest in AC units); every row is built by `ACSetup.from_normalized(x, snap=True)` (round to MIN + k STEP, clip to the knob box), so camber stays <= 0 and rear ARB <= 29000 (spec choices of `AC_CAR_knobs.md`). Rows are deduplicated by `ACSetup.digest()` across blocks (coarse grids: front spring 5 levels, rear 8, heave 11, wings 31, bias 17).
Design [J; sizes are Q4], nominal 640 setups:
| block | n | design |
|---|---|---|
| B | 1 | the baseline file (anchor; also the reproduction check, section 4) |
| G | 256 | scrambled Sobol (`scipy.stats.qmc`, seed 11) over the whole box; gate fails are drawn again and kept in `setups.jsonl` as infeasible rows |
| L | 256 | Sobol in the box baseline +- w, clipped to [-1, 1]: 128 with w = 0.15, 128 with w = 0.35 (where the driver was trained and where the setup agent will search first) |
| A | <= 60 | one knob at a time to +-0.3 and +-0.6 of the half-range from the baseline (15 x 4, duplicates after snapping dropped): per-knob sensitivity, the A2 "C4" group |
| H | 64 | held-out critic test: independent scramble seed 12, 32 global + 32 with w = 0.35; never used for fitting |
Feasibility: `ground_contact` (existing, `rlsetup/ac/car.py:118`, gate `raise`) is run for every candidate before any driving. Infeasible rows keep their knobs, gate heights and `feasible=false` (a critic feasibility target); they are not driven.
Hard-rule check (twice): at sampling time and again in the label worker before `reset`, every row must satisfy `ItemBounds.problems(saved_value) == []` for all 30 knob sections (`SetupBounds.load()`, as `setup_file.py:112`), be on the grid (`is_snapped()`), inside the box, and left = right. Any violation aborts the run; nothing is clipped silently.

## 4. How the driver laps each setup
- **Driver**: one frozen checkpoint, sha256 pinned in the manifest and asserted by every worker (which checkpoint: Q5). The policy has no setup input (`ObsConfig` frozen), so the setup acts only through the physics.
- **Treatment per setup**: no weight update (recommended; alternatives Q1). Env = the training env with `evaluation=True` and the setup passed as `reset(options={'setup': s})` (`evaluate.flying_lap(..., setup=s)`); start speed, track, line, split points as in the baseline run, so every setup starts from the same state. The env keeps the baseline's QSS profile and corner table (`env.py:205`; `reset(options['setup'])`, :509-514), used for the start speeds and the eval metrics only (no reward is learned from), so nothing is recomputed per setup except the QSS lap numbers.
- **Laps per setup**: 1 deterministic episode of 6 laps (laps 2-6 flying) + 10 stochastic 1-lap episodes, torch seeds 2000-2009 [J]: not the selection seeds 0-9 (winner's curse) and not 900-909 (reserved for the final comparison). 16 driver laps per setup. Det is bit-reproducible (A2 checked the same for fine-tunes), so it is run once.
- **Replicates**: 32 random drivable rows get the 10 stochastic laps again with seeds 3000-3009 (det not repeated) to measure the label noise of the stochastic columns; 8 rows are re-run whole at 6 workers to check bit-identical results.
- **Reproduction check before the run**: the baseline, with the in-loop seeds 0-9 and `eval_laps=6`, must reproduce `det_lap_times_s` and the 10 stochastic laps of the pinned checkpoint's own eval record (`evals.jsonl` row at its step) to 1e-9 s. If `record_telemetry=False` or the process pool changes a bit, this fails and nothing else runs.

## 5. Label definition (fastest lap)
Stored per setup, always: `det_laps_s`, `det_termination`, `det_fail_s`, `det_n_flying`, `det_fastest_s` (= min of the flying laps 2-6), 10 stochastic records (`clean`, `lap_s`, `termination`, `fail_s`), `sto_clean`, `sto_fastest_s` (min of the clean laps), `sto_mean_clean_s`, `qss_path_s`, `qss_line_s` (same g-g-v, IQP line `docs/results/bcn_line_setup/line_iqp_w3.csv`), `gate_front_mm`, `gate_rear_mm`.
- **Reliable** (as the driver's best rule, `train_config.py:294`): `det_n_flying >= 2` and `sto_clean >= 7/10`.
- **Primary label y** [proposal; Q2]: `det_fastest_s` of a reliable row. Second column `sto_fastest_s` always when >= 1 clean stochastic lap (A3 reported both det and stochastic fastest). No lap times are averaged, no seed is selected after the fact.
- **Gap** = y / `qss_line_s` (the driver's own gap measure, baseline 86.47 / 82.86 = 1.044) and `y - qss_path_s` as the critic's residual target (A2 two-head idea).
- **Failures** (Q3): `InfeasibleSetup` -> `feasible=false`, no episodes. Off-track / wrong-way / stall / truncation -> recorded with the failure position; the row stays, y = missing, `reliable=false`; the failure indicators and `sto_clean/10` are the target of a reliability head. A simulator exception -> `status=error`, one retry, then kept as error (never a silent drop). Nothing is replaced by a penalty time in the stored file; any imputation is done in the critic code and named there.

## 6. Compute on the Mac (10 cores, 16 GB)
- Per setup, one process: about 26 s eval (upper bound, section 2) + 0.5 s QSS x2 (path and line) + gate = about 27 s. 640 setups = 17,300 s = **4.8 h single-process**, 10,240 driver laps. Replicates +0.15 h, reproduction check +1 min; the pilot's 48 setups are part of the 640.
- Parallel: workers are independent spawn processes (the AC car registers at import, T8 of `test_acknob_processes.py`). With 6 workers, linear scaling would give 0.8 h; A3 measured far less than linear for fine-tune jobs (about 55 jobs/h at cap 6, mean job wall 394 s vs about 100 s alone, A3 §1; gradient steps contend, frozen sim steps probably less). **Planning figure: 1-2.5 h wall**; the pilot measures it.
- Pilot S0 (48 setups: baseline, 16 G, 16 L, 15 A): about 22 min single-process, 5-10 min parallel. It gives the reliable share vs distance to the baseline and the real jobs/h, before the full run.
- For comparison (not recommended, Q1): A3-style K* = 10k fine-tune per setup (62 s update, mean job 394 s wall at cap 6 on the OCD F1 car; AC not measured; per-setup QSS profile + corner table rebuilt) = about 55 jobs/h, 640 setups about 12 h wall, and fine-tune seed noise (A2: 0.15 s on the 7-lap mean, 0.3-0.4 s on a det lap) enters every label.
- Memory: one env + policy per worker (the 4b training used 4 spawn envs plus a 1M buffer on this machine); no buffer here. Cost to the later comparison: 640 x 16 = 10,240 driver laps for the dataset (Q6).

## 7. Outputs
`runs/mac/L5/bcn_ac_labels1/` (gitignored) and, once accepted, `data/ac/labels/bcn_ac_labels_v1.csv` + `.json` (about 640 rows, committed):
- `setups.jsonl`: id, block, `x` (15), the 15 AC values, `saved_values()` (the numbers to type into the game), digest, gate heights, `feasible`.
- `labels.jsonl`: one record per setup (section 5), append-only, keyed by digest, so a killed run resumes and a second driver adds a second file, never overwrites.
- `manifest.json`: sha256 of `setups.jsonl`, driver sha256, `AcCarConfig.digest()`, replica sha256, rlsetup commit (clean tree; `data/ac/replica_f1modell_v2.json` and the 4b caches are untracked now: commit or record sha256, as 4b §9.1), seeds, worker count, wall times.
- `docs/results/AC_LABELS_5.md`: the result table (reliable share per block, label spread, QSS vs driven correlation, failures by site). No thesis text.

## 8. Code needed (rl-coder; ocd_first_lap untouched)
1. `rlsetup/ac/label_sampler.py`: blocks B/G/L/A/H, dedupe, gate classification, the hard-rule check, deterministic given seeds (no ocd_lap needed except for the gate).
2. `rlsetup/ac/label_eval.py`: `label_setup(policy_path, setup, seeds) -> record` built on `evaluate.flying_lap` and `qss_functions`; a pure `aggregate(det_report, sto_reports) -> label fields` (testable without the simulator).
3. `scripts/ac_labels.py`: spawn pool, resume by digest, manifest, `--pilot`, `--check-repro`, `--replicates`.
Tests `tests/test_ac_labels.py`: (a) sampler reproducible (same digests for the same seed), blocks disjoint, counts as in section 3; (b) every row, plus the 2^15-corner extremes of the box and the box centre, snapped and `ItemBounds.problems == []` on all 30 sections, inside the box; (c) baseline row digest = `read_setup_ini(bcn_f1_best_ac.ini).digest()`; (d) block L stays inside [-1, 1] and A rows differ from the baseline in exactly one knob; (e) `aggregate` on synthetic episodes: reliable / not, `det_n_flying` 0/1/2/5, all-fail, 7/10 boundary, min over flying laps only (the out-lap excluded); (f) a gate-failing setup gives `feasible=false` and no episode; (g) resume skips finished digests and refuses a different driver sha256; (h) slow-marked smoke: baseline + 2 neighbours end to end, baseline reproduces the checkpoint's own eval record (section 4).

## 9. Risks (metric that shows each)
- **Driver familiarity**: the driver was trained on one setup; frozen, far setups may fail for the driver's sake, so the label measures car + driver fit (A2: aero 0.40 undrivable frozen). Shown by the reliable share and `y - qss_path_s` against the distance to the baseline in the pilot. The critic then learns a driver-conditional quality; fine when the loop keeps the same driver, a bias when it fine-tunes it (Q1).
- **Det fragility** (section 2): many missing det labels away from the baseline; the stochastic column and the reliability head carry those rows. Shown by `det_n_flying` vs distance.
- **Label tied to one checkpoint**: sha256 in every record; labels of two checkpoints are never mixed in one fit.
- **Replica placeholders**: camber default, toe angle per unit and rod-to-height are TODO in game (`AcCarConfig`, `CALIBRATION_STATUS`); labels are the replica's, not the game's. Camber is at the box top in the baseline, so the camber blocks explore only one side.
- **Gate edge**: the baseline front height is +3.4 mm; local boxes lose about 2-12 % of draws to the gate (section 2); rejected rows are kept, but a critic fitted on feasible rows only can propose infeasible setups.
- **Grid duplicates and narrow range**: dedupe removes nominal rows; the true count is reported in the manifest.
- **Selection bias**: seeds 0-9 chose the checkpoint, so labels use 2000-2009; 900-909 stay untouched for the comparison.
- **Contention**: parallel workers slow each other; wall-time estimate may be 2-3x too low (pilot).

## 10. Open questions for Ibrahim (recommendation given, not decided)
1. **Driver treatment per setup.** (a) Frozen, no update (recommended: 26 s per setup, no seed noise in the det column, the driver is the same for all rows; the pilot shows whether it works). (b) Frozen first, then a 10k fine-tune only for setups with `sto_clean < 7` (labels then mix two driver states; extra cost = failure share x about 6 min per job, known after the pilot). (c) A3-style 10k fine-tune for every setup (about 12 h, noisier, fixes unreliable far setups).
2. **Primary label.** (a) `det_fastest_s` of reliable rows, `sto_fastest_s` as a second column (recommended; the det column has no seed noise). (b) `sto_fastest_s` only (defined more often, noisy, about 2 s slower than det here: 88.4 vs 86.5 s). (c) one pooled "fastest clean lap" = min of both (always defined when anything is clean, but jumps by about 2 s where det fails, which breaks regression).
3. **Failures.** (a) Missing label + reliability head, QSS label kept (recommended, the A2 rule). (b) A penalty time (baseline y + X s; X is then a free parameter of every later result). (c) Drop failed rows (smaller, optimistic data; the loop will propose such setups).
4. **Size and mix.** (a) About 640 setups as section 3 (recommended: 4.8 h single, 1-2.5 h parallel, about 43 rows per input). (b) About 320 (half of every block, about 0.5-1.2 h wall; thin for a 15-input MLP on three held-out tests). (c) About 1,300 (double; 2-5 h wall). More rows can be appended later (append-only files), so (a) can grow after the pilot.
5. **Driver checkpoint.** (a) `checkpoints/best_bcn_ac.zip` (4.0M, six consecutive 5/5 det evals, in-loop 10/10) after a fresh-seed re-eval 900-909 (about 30 s) (recommended). (b) `best_bcn_ac_3M_passed.zip` (2.2M, has the fresh re-eval 9/10, but its successors had no det flying lap in all 11 evals from 2.4M to 3.4M, so det is fragile on that policy family). (c) Keep training at the 1% lr floor first.
6. **Budget accounting in the final comparison.** The 10,240 label laps are spent before the loop. (a) Report two curves: loop laps only and loop + label laps (recommended; costs nothing now). (b) Count labels in the budget of the RL agent only. (c) Treat as one-time pretraining like the driver, not counted.
