# Monza transfer probe (R6b driver), coder report, 27 Nov 2026

This was a measurement-only probe. Ibrahim approved it. I started no long run and did not touch ocd_first_lap.

- Driver: R6b, `runs/mac/D2/bcn_f1_r6b/seed0/checkpoints/best_aided.zip` (sha256 a57d0136…, asserted on load), with its `config.json`.
- Car: sf70h_f1, loaded from `ocd_first_lap-f1` (ee86683).
- Setup: the R6b native setup `bcn_f1_best`, 15 kN·m brakes, ERS/DRS off.
- rlsetup at 2e17a09 (branch sf70h-f1), plus the uncommitted changes listed in §6.
- All outputs are in `runs/monza_probe/`.

## 0. Summary

- **Zero-shot transfer is nil.** On Monza, R6b completes no lap: 0/5 deterministic flying laps and 0/20 clean stochastic laps.
  - Every attempt leaves the track in the Rettifilo chicane (U1, s ≈ 930 m), at the first corner after the main straight. The driver does not brake at all: it is at 79 m/s on full throttle at the QSS braking point (824 m) and only lifts at 911 m.
  - Started 300 m before each of Monza's 7 corners, it takes **none of them**. One failure (the start before U5) is on a straight.
  - The scripted demo driver laps Monza cleanly through the same env, so the env, line and tables are sound. The failure is the policy.
- **Barcelona control (same protocol):**
  - Deterministic: flying laps 84.51, 84.52 and 84.63 s, then off at U8 in lap 5.
  - Stochastic: 19/20 clean, mean 87.06 ± 0.20 s, mean of the first 7 clean laps 87.03 s (= A3's frozen label 87.03 s).
  - From 300 m before each corner it takes all 8.
  - The deterministic laps reproduce R6b's own eval at that checkpoint bit for bit (lap 1 85.17257951913174 s, lap 2 84.5078785667945 s).
- **100k fine-tune on Monza, 2 variants (≈ 7 min each):** neither produced a single clean evaluation lap. Every evaluation still fails at U1.
  - What was learned: braking for U1 at base lr, within 25k steps. First brake moves from 914 m to ~510–650 m and the speed at the chicane drops from 69 to 31–38 m/s. The QSS apex speed is 17 m/s, so it is still too fast.
  - At lr × 0.01 the braking point drifts back to ~800–830 m by 50–100k.
- **Throughput** (Mac M4, 4 subprocess envs, UTD 0.5; the learner process is the bottleneck at ~94 % of one core, workers ~6 % each):
  - **~255 env steps/s and ~120 grad updates/s; 6.5–6.7 min per 100k env steps (training only), 6.8–7.0 min including the probe's evals.**
  - R6b's own run, with its in-loop evals and guard, ran at 217 steps/s, i.e. 7.7 min per 100k.
- **Projection** (§4): about 15–40 min to a first clean Monza lap and 1–1.5 h to a lap within 8.6 % of QSS. A lap at R6b's Barcelona level (5.5 % over QSS on the line) would take ~9–10 h of Mac time, ×1.4 if learning scales with corner encounters. This assumes fine-tuning from R6b is no slower than the demos + BC from-scratch recipe was on Barcelona; this probe gives no evidence that it is faster.

## 1. What R6b needs on a new track and how I built it for Monza

None of R6b's tables could be reused. Each was rebuilt with the existing Barcelona tooling, track as a parameter.

| R6b dependency (Barcelona) | Used by | Monza equivalent | How |
|---|---|---|---|
| Track `Catalunya` (`Track.path` = progress coordinate, edges) | obs (edge preview, track position), progress, off-track | `Track('Monza')`, 5,776.4 m | ocd_first_lap-f1's existing `results/Monza/safe_line.csv` cache; checked valid and untouched (mtime unchanged) |
| ξref `csv:docs/results/bcn_line_setup/line_iqp_w3.csv` (IQP min curvature, w_veh 3.0 m) | obs (e, heading error, 20 preview points), line penalty, shaping Φ = −\|e\| | `runs/monza_probe/line_Monza_iqp_w3.csv` (L 5,765.0 m) | `sha_line_setup.min_curv_line(3.0, track, iterate=True)`, the same call that produced the Barcelona CSV. Rebuilt Barcelona w3.0 with it: **identical** to the committed CSV (max \|diff\| 0.0 at 6 decimals). Monza footprint fit 100 %, min clearance **+0.318 m** (Barcelona w3.0: +0.01 m); \|κ\|max 0.062 1/m |
| QSS profile on Track.path, setup bcn_f1_best (`data/qss_profile_Catalunya_bcn_f1_best_sf70h_f1_brake15000.npz`) | start-speed rule (training, eval, retries), demo/settle target | `runs/monza_probe/qss_profile_Monza_bcn_f1_best_sf70h_f1_brake15000.npz`: **89.22 s**, v 15.5–83.6 m/s | `qss_profile.load_or_build(track, path=…)` |
| Corner table on ξref (QSS on the line, apexes, windows; `data/corner_table_<key>.json`) | R4 speed potential targets, line-penalty windows, R5 apex split and exit-speed term, retries | `runs/monza_probe/corner_table_Monza.json`: **7 units**, QSS on the line **86.54 s** | `corners.load_or_build(…, path=…)`; same detection settings (prominence 5 m/s, merge 150 m) |
| Manual apex split U1 @ 930 m (`split_units (1,)`, `split_at_m (930,)`, DECISIONS #33, Barcelona T2) | R5 apex split | **dropped**: every unit splits at its last apex | 930 m is Barcelona-specific (it would raise on Monza) |
| Valid start points | resets, retries | settle check every 100 m × f ∈ {0.3, 0.5, 0.7}: **174/174 on track**, max \|e\| at hand-over 0.63 m, max \|track position\| 0.74; eval start s0 5,576 m, v0 39.4 m/s | `check_line_starts.settle_check` |
| Guard probe starts (`probe_starts.json`) | CollapseGuard (training only) | not built | not used by the probe |

Monza corner units (Track.path s [m]; QSS apex speeds [m/s]):

| Unit | Corner | Window | Apexes | v_qss apex |
|---|---|---|---|---|
| U1 | Rettifilo (chicane) | 824–1113 | 934, 963 | 17.1, 17.7 |
| U2 | Roggia (chicane) | 2040–2334 | 2145, 2184 | 24.9, 24.9 |
| U3 | Lesmo 1 | 2475–2723 | 2573 | 51.8 |
| U4 | Lesmo 2 | 2803–3028 | 2878 | 38.5 |
| U5 | Ascari (part 1) | 3856–4070 | 3944 | 36.8 |
| U6 | Ascari (part 2) | 4100–4282 | 4132 | 51.5 |
| U7 | Parabolica | 5083–5318 | 5168 | 53.5 |

Curva Grande is flat-out in QSS, so it is not a unit. The corner names are my reading of the stations, not checked against a map.

**Kept unchanged on purpose** (the driver definition, `transfer_env_config` asserts nothing else moves):

- reward weights: line k 0.0705 / pre-apex 0.141, free bands, cap, exit k 20/150 per m, speed potential 20 / σ 0.3, penalties, γ
- obs layout and scales, action repeat, throttle remap, setup, car, brakes, retries, crash emphasis

Some of these were sized on Barcelona: see §5.

Other observations:

- **Top speed is not out of distribution.** v_qss max is 83.6 m/s on Monza and 83.4 m/s on Barcelona with this setup: the car's own limit, not Monza's.
- **Barcelona QSS cache.** The `data/` cache was built on another platform, so its key (Track.path / binary / OCD config hashes) does not match. It is recomputed in memory with the same 84.742 s, and the line QSS is 80.10 s (docs: 80.111 s). It changes nothing (the control reproduces R6b's eval bit for bit).

## 2. Zero-shot (no training)

Protocol, identical on both tracks:

- one deterministic episode of 6 laps from the env's eval start (200 m run-in at 0.5 × v_qss; laps 2–6 flying)
- 20 stochastic 1-lap episodes (torch seeds 0–19) from the same start: the A2/A3 stochastic-lap protocol, where lap 1 includes the run-in
- one deterministic episode per corner, starting 300 m before its window

| | Monza | Barcelona (control) |
|---|---|---|
| Deterministic | 0/5 flying laps; off at **U1, 934 m**, 69.5 m/s, e +4.5 m | lap 1 85.17, flying **84.51 / 84.52 / 84.63 s**, then off at U8 (3,967 m) in lap 5 |
| Stochastic | **0/20 clean**; 20/20 off at U1 (925–934 m, 60–68 m/s) | **19/20 clean**, mean **87.06 s**, sd 0.20, min 86.73, mean of first 7 87.03; 1 off at U5 |
| Per-corner starts | **0/7 taken**: U1 @934, U2 @2143, U3 @2583, U4 @2902, U5-start off on the straight before Ascari @3749, U6-start off in U5 @3992, U7 @5211 | **8/8 taken** |
| Gap to QSS on the line | – | 84.51 / 80.10 = 1.055 |

Where it goes off on Monza:

- **U1**: no braking. Full throttle at 79 m/s through the QSS braking point. It brakes only at 911–914 m, 20 m before the chicane apex, and the car leaves at the first apex.
- On the main straight R6b drives ~1.5–2 m right of the line.
- **Serraglio straight (from the U5 start)**: the track is 8 m wide in the track data and the IQP line runs ~1.5 m from the right edge. The driver lifts at 56 m/s (QSS 83 m/s), drifts 0.5 m right of the line and leaves the track.
- The other corners: off inside the window, before or at the apex.

**Env check.** The scripted demo driver (`DemoPolicy`) through the same Monza env completes 2 clean laps:

| Track | at 0.6 × v_qss | at 0.8 × v_qss |
|---|---|---|
| Monza | 148.8 / 148.7 s, max \|e\| 0.6 m, no obs clipped | 116.2 / 116.0 s, max \|e\| 1.1 m |
| Barcelona | 141.1 / 141.1 s | 111.2 / 110.5 s |

So line, tables, starts and observations are fine on Monza.

Files:

- `runs/monza_probe/zeroshot_Monza/result.json` and `zeroshot_Catalunya/result.json` (all episodes, failure sites, per-unit times, per-corner starts, provenance)
- `det_trace.npz` in each folder

## 3. Fine-tune probe: 100k env steps on Monza

Settings, the R6b training settings except where noted:

- 4 `SubprocVecEnv` envs (spawn), `gradient_steps` 2 per vector step (UTD 0.5), batch 512, n-step 3, γ 0.992, τ 0.005
- target entropy −3, **alpha learned** (alpha lr 3e-4, starting at R6b's 0.0607)
- crash retries (p 0.75, learn 150 m before the braking point) and crash emphasis (×3, 2 s), on from step 0: lifetime offset 8M, as in R6b
- **empty replay buffer** (1M capacity), no update before 10 × 512 transitions (the train.py rule)
- no frozen-actor critic phase, no guard, no in-loop evals (the probe's own evals instead)
- seed 0, torch 1 thread on CPU
- evaluation at 0, 25k, 50k, 75k and 100k: 1 deterministic 6-lap episode + 10 stochastic laps. The snapshots were also re-run with 20 stochastic laps + per-corner starts.

Two runs:

- **lr1** = base lr: actor 1e-4, critic 3e-4 (as instructed: "normal lr, not the 0.01 scale").
- **lr001** = lr × 0.01: actor 1e-6, critic 3e-6. **This is what R6b actually trained at.** R6b's lifetime schedules put the lr decay (3M → 6.2M) past its floor for the whole run, and the checkpoint has `lr_scale` 0.01 pickled. The instruction "R6b settings, normal lr" is self-contradictory, so I measured both (§5).

Learning curve, **lr1** (base lr):

| env steps | train wall [s] | grad updates | α | critic loss | det | sto clean | first brake before U1 [m] | v at 824 m [m/s] | v when off [m/s] | corners taken from 300 m | train episodes / terminal failures (per 25k) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.061 | – | off U1 934 | 0/10 (0/20) | 914 | 78.7 | 69.5 | 0/7 | – |
| 25k | 85 | 9,940 | 0.279 | 27.7 | off U1 929 | 0/10 (0/20) | 513 | 51.8 | 32.6 | 2/7 (U3, U7) | 71 / 71 |
| 50k | 185 | 22,440 | 0.237 | 25.5 | off U1 924 | 0/10 (0/20) | 656 | 54.4 | 30.8 | 0/7 | 76 / 75 |
| 75k | 284 | 34,940 | 0.206 | 16.5 | off U1 933 | 0/10 (0/20) | 600 | 59.7 | 34.3 | 1/7 (U7) | 51 / 51 |
| 100k | 386 | 47,440 | 0.172 | 17.6 | off U1 934 | 0/10 (0/20) | 508 | 52.8 | 37.8 | 2/7 (U5, U7) | 48 / 46 |

At 100k, 4/20 stochastic laps go off on the main straight at 774–824 m, under braking, 0.8–0.9 m left of the line: the new braking is not yet stable. Deterministic top speed falls from 79 to 64–73 m/s.

Learning curve, **lr001** (R6b's lr):

| env steps | α | critic loss | det | sto clean | first brake [m] | v at 824 m | v when off | corners taken | terminal failures / train episodes (per 25k) |
|---|---|---|---|---|---|---|---|---|---|
| 25k | **0.899** | **1,061** | off U1 936 | 0/20 | 507 | 48.7 | 35.0 | 4/7 (U4–U7) | 58/58 |
| 50k | 0.519 | 511 | off U1 925 | 0/20 | 797 | 53.5 | 41.4 | 2/7 | 46/49 |
| 75k | 0.177 | 156 | off U1 926 | 0/20 | 822 | 58.4 | 45.2 | 1/7 | 41/42 |
| 100k | 0.176 | 82 | off U1 925 | 0/20 | 828 | 63.8 | 41.5 | 1/7 | 42/44, **all 42 at U1** |

At lr × 0.01 the critic cannot fit Monza's returns in 100k (loss 1,061 → 82, vs 17–28 at base lr), and α (whose lr is not scaled) jumps to 0.9 before settling. The early U1 braking is lost again by 50k. This regime (A3's per-setup fine-tune) does not adapt R6b to a new track.

Throughput (env steps = SB3 num_timesteps over 4 envs; grad updates = SB3 `_n_updates`):

| | env steps/s | grad updates/s | wall per 100k | incl. evals |
|---|---|---|---|---|
| lr1 (battery, 100 %, awake) | 259.3 | 123.0 | 386 s (6.4 min) | 405 s |
| lr001 (AC, under caffeinate) | 250.5 | 118.8 | 399 s (6.7 min) | 419 s |
| R6b's own run (in-loop evals every 50k + guard every 10k) | 216.7 | 108.9 | 461 s (7.7 min) | – |

The grad-update rate includes the first 5,120 steps without updates (47,440 updates per 100k). Evals are short here because every episode crashes at ~1 km. A full eval with laps completed costs ~30 s (Barcelona: 25 laps in 44 s).

Files, `runs/monza_probe/finetune_Monza_{lr1,lr001}/`:

- `config.json`: args, checks, the env config, the driver's full train config, provenance (both repos' git state, rlsetup source hashes, ocd_lap code_version)
- `curve.jsonl`, `summary.json`
- `step_{0,25,50,75,100}k.zip` (no buffer), `det_trace_*k.npz`
- logs: `finetune_Monza_*.log`
- snapshot re-evaluations: `zeroshot_Monza_{lr1,lr001}_{25,50,75,100}k/`

Note: the first lr001 attempt was stopped because the Mac went into clamshell sleep on battery (06:56) and maintenance sleep (07:04). Its partial log is in the session scratchpad, not in `runs/`. The rerun used `caffeinate -is`. lr1 ran 06:46–06:53, before the sleep.

## 4. Projection to a clean, competitive Monza lap

Nothing in the 100k probe can be extrapolated: zero clean laps in either variant, and the only measurable progress (U1 braking) saturates by 25k without getting through the chicane. So the projection uses the **Barcelona from-scratch curves of the same recipe** as a prior:

- bcn_f1_r5 and bcn_f1_r6_scratch: demos + BC, then SAC with R5 reward, retries, crash emphasis, lr decay 3M → 6.2M
- converted to Monza via the measured wall per 100k (6.5 min train-only to 7.7 min with R6b-style in-loop evals and guard)

The bars are given as a ratio to the QSS lap on the line (Barcelona 80.10 s, Monza 86.54 s):

| Bar | Barcelona (det lap 2) | Monza equivalent | Env steps to reach it (r5 / r6_scratch) | Mac wall |
|---|---|---|---|---|
| first clean det lap | any | any | 0.50M / 0.25M | 16–39 min |
| stochastic ≥ 50 % clean | – | – | 0.25M / 0.20M | 13–19 min |
| ≤ 1.086 × QSS | 87.0 s | 94.0 s | 1.20M / 0.90M | 58–92 min |
| ≤ 1.061 × QSS | 85.0 s | 91.8 s | 4.60M / 4.25M | 4.6–5.9 h |
| R6b level 1.055 × QSS | 84.5 s | 91.3 s | ≈ 8M (R5 7M + R6b 1M) | 8.7–10.3 h |

Assumptions (each can break the numbers):

1. **Fine-tuning from R6b is at least as fast as demos + BC from scratch was on Barcelona.** The probe does not show it is faster.
   - For: U1 braking appears within 25k.
   - Against: the policy starts confident and wrong (α low, then α jumps 3–15×); after 100k it takes ≤ 2/7 corners from a 300 m lead, and BC'd scratch drivers lapped Barcelona at 250–500k.
   - A Monza from-scratch run would be the control. The scripted demo driver laps Monza, so demos + BC on Monza are available: ~2 min demos, ~20 s BC, as on Barcelona.
2. **Monza costs the same env steps per bar as Barcelona.** Monza has 1.21 corner units per km against 1.74 on Barcelona, so a fixed number of env steps sees ~30 % fewer corner passes. If learning is corner-encounter-limited, multiply by ~1.4. Its two chicanes at 17–25 m/s after > 80 m/s straights have no Barcelona counterpart in braking energy.
3. The same recipe and schedule as the Barcelona runs: lr decay from 3M, retries and crash emphasis from 500k, guard. Those runs reached the bars under that schedule.
4. The Mac is awake (caffeinate), on its own, 4 envs, UTD 0.5. The learner is single-thread bound, so more envs without more updates would not speed this up.
5. Bars are deterministic lap 2 on the native setup bcn_f1_best. That is a Barcelona QSS-best setup, not a Monza setup; its Monza top speed equals Barcelona's (83.6 m/s), so it is probably over-downforced for Monza.

For the setup loop (A3 style, 10k fine-tune per setup at lr × 0.01): on a new track this cannot work from R6b. A Monza p0 driver has to be trained first, as PROJECT_CONTEXT §4 "Production" already says ("A new track first needs a p0 driver-training phase").

## 5. Open points for the architect (not decided here)

1. **Initialisation:** R6b fine-tune vs Monza from scratch (demos + BC on Monza) vs both as an A/B. The probe found no useful zero-shot prior.
2. **Replay buffer:** empty (used here) vs Barcelona data (R5's 1M buffer, relabelled to R6 throttle; observations are track-relative, so the data is valid but off-distribution) vs Monza demos prefill (the scratch path).
3. **Learning rate:**
   - the instruction says "R6b settings" and "normal lr", but R6b trained at lr × 0.01 throughout (lifetime schedule past 6.2M)
   - measured: base lr keeps the U1 braking; × 0.01 loses it and leaves the critic unfit after 100k
   - choice open: base lr, a decay schedule like the scratch runs, or something else
4. **Alpha:** learned (used), with an excursion from 0.061 to 0.28 (lr1) or 0.90 (lr001), then about 0.17–0.18 at 100k. Options: learned, frozen, reset to `auto_0.1`, or a separate α lr.
5. **Critic warm-up:** R6b had a 20k frozen-actor critic phase after its warm start; not used here. With an empty buffer on a new track the critic starts miscalibrated, which may matter more than on Barcelona.
6. **Track-specific reward sizes kept from Barcelona:**
   - line k 0.0705: sized as 160 per lap / 2,269.9 m of Barcelona windows. Monza has 1,686.9 m of windows (29 % of the lap), so the same rule would give 20 × 7 / 1,686.9 = **0.083**.
   - exit k 20/150 per m: Monza's maximum exit term is 137 per lap = 2.4 % of the lap's progress, vs 3.5 % on Barcelona.
   - manual split points: none chosen for Monza. U1 and U2 are two-apex chicanes and split at their second apex.
7. **ξref width:** IQP w3.0 was kept so e/heading/preview mean the same as in training (clearance +0.32 m). On the 8 m wide Serraglio straight the line sits ~1.5 m (CoG) from the edge, where a 0.5 m lateral error leaves the track. A wider allowance (w4.0, as `bcn_f1_r4_w4`) is an option for a new driver, not for transfer.
8. **Setup for a Monza driver:** bcn_f1_best (native, used here) vs a Monza QSS-best setup (`sha_line_setup.py sweep` would need a Monza entry in TRACKS and an OCP line, or a variant without the OCP line).
9. **Guard probe starts, eval cadence and schedule offsets** (retries / crash emphasis from 500k as in scratch runs, vs from 0 as in R6b's lifetime offset) for a real Monza run.

## 6. Code changes (main repo, branch sf70h-f1, not committed)

- `scripts/sha_line_setup.py`, **one line**: `min_curv_line` reads the centre line of its `track` argument (`track.name`) instead of the module global `TRACK`. Bit-identical for the existing callers (`configure()` sets `TRACK` and they pass `Track(TRACK)`). Checked: the rebuilt Barcelona IQP w3.0 equals the committed CSV.
- `scripts/track_transfer_probe.py`, new: `build`, `zeroshot` (also `--checkpoint`, per-corner starts) and `finetune`, with track as a parameter. It reuses `sha_line_setup.min_curv_line` / `footprint_check`, `qss_profile.load_or_build`, `corners.load_or_build`, `check_line_starts.settle_check`, `DrivingEnv`, `StagedSAC`, `evaluate.flying_lap`, `vec.build_vec_env`, `RetryCallback` and `CrashEmphasisCallback`. It writes only under `--out` (never `data/`). Every run writes its config, both git states and the ocd_lap provenance.
- `tests/test_track_transfer_probe.py`, new, 10 tests: the env transfer changes only track, reference and split points; failure-site location incl. windows wrapping through 0; stochastic summary; rates; the CSV reference resolves; `min_curv_line` reads the track's own centre line.

How to run:

```sh
cd /Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent
export PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:. OMP_NUM_THREADS=1
.venv/bin/python scripts/track_transfer_probe.py build --track Monza                    # 1.5 min
.venv/bin/python scripts/track_transfer_probe.py zeroshot --track Monza                 # 10 s
.venv/bin/python scripts/track_transfer_probe.py zeroshot --track Catalunya             # 45 s (control)
caffeinate -is .venv/bin/python -u scripts/track_transfer_probe.py finetune --track Monza --tag lr1 --lr-scale 1     # 7 min
caffeinate -is .venv/bin/python -u scripts/track_transfer_probe.py finetune --track Monza --tag lr001 --lr-scale 0.01
.venv/bin/python scripts/track_transfer_probe.py zeroshot --track Monza --checkpoint runs/monza_probe/finetune_Monza_lr1/step_100k.zip --tag lr1_100k
```

Tests, actual output:

- `pytest -q tests/test_track_transfer_probe.py`: `10 passed in 0.06s`.
- Full suite, `pytest -q -m "not slow"`: `4 failed, 853 passed, 20 skipped, 6 deselected in 84.21s`. The 4 failures also fail with my `sha_line_setup.py` edit stashed, so they are not from this work:
  - `test_qss_profile.py::test_cached_file_matches_fresh_computation`: the `data/` Shanghai cache key does not match the current ocd_first_lap sources.
  - 3 × `test_r4_scratch.py`: the test's preset list does not include `bcn_f1_r6_scratch` (added in 2e17a09).

Determinism:

- torch 1 thread on CPU; `set_random_seed(seed)` seeds python, numpy, torch and env i with seed + i.
- Evaluation envs are separate and restore the torch RNG.
- Zero-shot results were identical across the two zero-shot runs of each track, and the Barcelona control equals R6b's logged eval.
- I did not run any fine-tune twice to check bitwise repeatability (subprocess envs; no known source of nondeterminism on CPU).

## 7. Things I was unsure about

- **lr**: the instruction conflicts with R6b's actual training lr (§5.3). I ran both instead of picking one.
- **Line width**: I kept R6b's IQP w3.0. Barcelona's rule (the tightest IQP line whose footprint fits) might give a narrower line on Monza; I did not sweep widths.
- **Corner names** in the §1 table are my reading of the stations.
- **Other processes on the Mac**: idle Python worker processes (pids 41777–41784, 37 CPU-min each, 0 % CPU now) and a Virtualization VM (~10–28 % of a core). They are not mine and I left them alone. The lr001 throughput may include some VM contention.
