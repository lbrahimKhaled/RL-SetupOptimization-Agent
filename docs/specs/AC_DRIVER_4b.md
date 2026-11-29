# 4b: R6b driver fine-tuned on the AC replica car, Barcelona (run `bcn_ac_f4b`, placeholder name)

Status: draft for architect review, 29 Nov 2026. Not implemented, nothing trained. Copies the recipe of `docs/specs/MONZA_driver_m1.md` (M1) with the car changed instead of the track.
Labels: [F] Ibrahim's decision, [C] code read or a measurement made for this spec (scratch scripts, nothing committed), [J] my judgement.
Launch env: `PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1` (the venv's default ocd_lap has no AC CarSpec: `sources.ocd_lap_supports_ac()` is False there [C]).

## 0. Decided by Ibrahim
1. Init = R6b. Env = AC replica car `ac_sf70h` (rlsetup/ac) on Barcelona (`Catalunya`). Run on the Mac.
2. Setup = the AC version of bcn_f1_best: `data/ac/setups/bcn_f1_best_ac.ini` (saved by the game, committed 2e3d855). Every knob inside setup.ini MIN..MAX and snapped (memory rule).
3. AC car parameters: brake 7800 N m, turbo `ctrl_turbo0` (`rlsetup/ac/data.py:34-39`, defaults).
4. Files like M1: no periodic checkpoint series; best by the M1 rule (>= 7/10 clean stochastic laps, then fastest deterministic flying lap); one rolling replay buffer.

## 1. Goal, reference, success criterion
- Goal: a reliable Barcelona driver on the AC car, the base for later per-setup fine-tunes (they start from it, so it must be reliable and settled at low lr, as M1 §1).
- QSS reference [C, measured with `rlsetup/ac/qss.py`, snapped setup, 7.8 kN m]: for the file's setup 87.514 s on Track.path (306.3 km/h) and **82.861 s on the IQP w3.0 line** (306.6 km/h). ac_default: 88.443 s / 305.7 km/h on Track.path (= the 88.44 s / 306 km/h given), 83.735 s on the line.
- Success [J; thresholds are OPEN Q1]: a best checkpoint (M1 rule) whose fresh-seed re-eval (seeds 900-909, A3 protocol) has det_fastest <= 1.06 x 82.861 = 87.8 s and >= 9/10 clean stochastic laps.
  Comparators: R6b on its own car 1.055 (84.51 s / 80.10 s), M1 on Monza 1.046 (90.52 s at 5.7M / 86.54 s, status.json `best_monza`).
- The AC QSS has steady boost and no turbo lag (`qss.py:5-8`): optimistic, so the AC gap may be structurally larger than R6b's.

## 2. Measured for this spec (R6b best_aided, setup from the file, IQP w3.0 line, AC car; scratch scripts)
- **Zero-shot**: the deterministic run and 3 stochastic laps (seeds 0-2) all end off track at s = 844-847 m (T1 apex 840 m), after 274-290 km/h on the straight. Same failure mode as R6b on Monza (M1 §1). Braking learned for 15 kN m is too late for 7.8 kN m [J].
- Demo driver on this env (`DemoPolicy`): 2 clean laps at f = 0.6 (145.9 s) and 0.8 (110.4 s); f = 0.9 leaves the track at decision 601. M1's demo fraction 0.5-0.8 works.
- Corner table on the line (AC QSS): 9 units; U1 window 710-1058 m, apexes 840 and 948 m. R6b's manual split 930 m (`split_units=(1,)`) lies in U1's window.
- Setup file: all 15 knobs inside the knob box, on the grid, left = right (decoded with `car_probe/setups.py:239` and `KNOBS`). Differs from ac_default in 7 knobs: ARB front 48000 (64000) N/m, rear 23000 (15000), wing front 17 (14), rear 13 (16), brake bias 58 (54) %, toe front 31 (50), rear 8 (6). Ground gate (85 m/s hold) passes: front +3.4 mm, rear +57.7 mm.
- M1 cost [C, evals.jsonl last record]: wall_train 30,172 s + wall_eval 1,790 s for 6.5M steps = 8.9 h compute, 215 env steps/s (24 h elapsed because of pauses). 43 of 66 Monza evals had det_n_flying >= 2.

## 3. Start checkpoint and warm start
- `runs/mac/D2/bcn_f1_r6b/seed0/checkpoints/best_aided.zip`, sha256 a57d0136aa1a7a7fcafeee7f7e9375fcc7797a8ce088088b0b9ad5152bb69654 (verified today; `train_config.py:812`), asserted on load. The R6b folder stays read-only.
- Same mechanism as M1, existing code: `warm.transfer=True` (`train_config.py:186`, `agent.py:266-306`, `train.py:928`): actor, both critics + targets, log alpha 0.0607, three Adam states; step counter 0; `lifetime_schedules=False`; no init buffer.
- The env check (`agent.transfer_env_diffs`, `agent.py:232`) allows only `warm.transfer_env_diffs`. This run sets it to {car, setup, max_brake_torque_Nm, demo.brake_cap, retry.start_step, eval_laps}: **a config change, no agent code**. Track, xi_ref, split points, reward and obs stay equal to R6b's config.json and are therefore checked.

## 4. Env, obs, action, reward: what carries over and what changes
Unchanged (R6b's config.json): xi_ref = IQP w3.0 (`docs/results/bcn_line_setup/line_iqp_w3.csv`), reward weights per metre (line 0.0705 / 0.141, bands 0.5 / 0.2 m, cap 0.5, exit 20/150 per m, speed potential 20 with sigma 0.3, c 0.1, penalties, gamma 0.992), apex split U1 at 930 m, throttle remap (0.70, 0.85), action repeat 2, ERS / DRS off, start rule, obs layout and scales (`ObsConfig`, frozen, `config.py:109-111`).
Why the reward stays per metre: M1 §2.2 (it defines the driver; targets follow the car automatically, below).
Changes, each with its mechanism [C]:
- **Car** `ac_sf70h`, **setup** = new named setup (section 8.2), **brake torque** 7800 N m in `EnvConfig.max_brake_torque_Nm` (`rlsetup/ac/env.py:29-34`). The backend maps pedal to torque as max_brake_torque x pedal (`ocd_lap/backend.py:187-189`): the same action now gives 52 % of R6b's torque (7.8 / 15 kN m).
  `make_backend` refuses the generic 12 kN m for this car (`driving/backends.py:16-20`).
- **Demo driver**: `brake_cap` 0.603 (= 4.7 kN m absolute, R6b: 0.3 x 15 kN m = 4.5 kN m), traction 0.06 / 0.03 as R6b (`rlsetup/ac/env.py:20-26`).
- **Steering**: action +-1 = the car's lock, 0.314 rad here (replica `car_spec.steer_max_rad`) against 0.30 (`demo_driver.py:35`, `env.py:202`): +4.7 % road-wheel angle for the same action. The obs scale stays 0.6 rad, so the observed steer range is +-0.52 instead of +-0.5 (`config.py:153`). Small [J]; no change.
- **QSS reference and targets**: automatic. `qss_profile.qss_functions` and `ac/car.py:83-104` route the AC car to `rlsetup/ac/qss.py`, so the speed potential, exit terms, corner table and start speeds use the AC profile (numbers in section 1). New data/ caches are built (QSS profile, corner table, demos).
- **Obs normalisation**: unchanged. Speed scale 80 m/s against a 85 m/s top speed gives obs 1.06 (clip 10). The obs holds no QSS speed (`env.py:100-111`), so the car's braking ability reaches the policy only through learning.
- Footprint 4.58 x 2.00 m (replica) against 5.01 x 2.07 m (sf70h_f1): the IQP w3.0 line fits at least as well [J]; pre-launch check 9.4.
- Retries (p 0.75, learn_before 150 m) and crash emphasis (x3, last 2 s) **on from step 0** (`retry.start_step=0`, `crash_emphasis.start_step=0`), as M1, since the zero-shot dies at T1 on every attempt.

## 5. Learning settings (M1 §2 unchanged unless stated)
- Buffer 1M, **prefilled with 200k AC demo transitions** (demo config of R6b: noise (0.05, 0.1, 0.1), fraction 0.5-0.8, gate 0.8), no BC, no R6b rows (they are sf70h_f1 physics). Why: the policy never saw a corner at survivable speed with this brake; M1 §2.3 (RLPD / WSRL reasoning). Confirm: OPEN Q4.
- Critic warm-up: 20k env steps, actor and alpha frozen, 0 offline grad steps. Then unfreeze. Actor lr 1e-4, critic 3e-4, scale 1.0 at the start (R6b's checkpoint carries scale 0.01; M1 §2.1 overwrites it with 1.0; assert in status.json).
- Alpha learned, target -3, starts at 0.0607, frozen only in the warm-up. Guard on (threshold 0.4, window 200k, 8 probe starts, baseline = the zero-shot probe).
- 4 spawn envs, UTD 0.5, batch 512, n-step 3, tau 0.005, net 3x256 with 2 LayerNorm critics, torch 1 thread, seed 0 (unchanged).

## 6. Schedule and evaluation (budget and gates are [J], OPEN Q2)
- **3.0M env steps.** lr scale 1.0 to 1.0M, linear decay to 0.01 at 2.5M, held to 3.0M. Why: the decay delivers final pace and reliability (M1 §2.5); the track is known to R6b, so I take half of M1's length. No evidence yet for this length; the 1.0M point is the first look.
- Compute: 3.0M / 215 steps/s = 3.9 h, plus about 31 evals x 27 s = 0.2 h: **about 4.2 h**, if the AC backend steps as fast as sf70h_f1 (not measured; the smoke measures it).
- Eval at step 0, every 100k, and at the end: 1 deterministic episode of 6 laps (laps 2-6 flying) + 10 stochastic 1-lap episodes (seeds 0-9), M1 §3. Step 0 records the zero-shot.
- Best rule = M1 `BestRuleConfig` (`train_config.py:294`): eligible if det_n_flying >= 2 and sto_clean >= 7/10; score det_fastest_s; ties within 0.05 s go to more sto_clean, then lower sto_fastest_s. Records gap = det_fastest / 82.861.
- Stop rules (`EscalateConfig`, `train_config.py:327`): E1 at 500k: stop if no eval had det_n_flying >= 1 and the best sto_clean <= 2/10. E2 at 1.5M: stop if best det_fastest > 90.0 s (1.086 x 82.861, M1's ratio). A stop is reported to Ibrahim; the spec picks no next step.
- Files: `checkpoints/best_bcn_ac.zip`; rolling `last.zip` + `replay_buffer.pkl` (about 1.3 GB), overwritten atomically at every eval (100k steps, about 8 min of training); no `step_*.zip` (`checkpoint_interval=None`). Provenance: config, git hash, ocd_lap and `ac_car` block (`env.py:270`).

## 7. Risks (metric that shows each)
- Same T1 failure persists, or the critic unlearns after the unfreeze: step-0 and early evals, critic loss, Q vs MC, critic check at the unfreeze (M1 saw 0.38 against tol 0.08; an event only).
- The brake torque is a parameter with 55 % evidence (`data.py:34`, `CALIBRATION_STATUS`): a changed in-game value invalidates the driver (cache keys change with `AcCarConfig.digest`). OPEN Q5.
- Structural QSS gap (no turbo lag, steady boost): the gap criterion may not be reachable; judge with the demo-driver and QSS-on-line numbers first.
- Det-policy fragility (M1: 23 of 66 evals without 2 flying laps): fewer eligible evals, noisy best. Winner's curse: in-loop score against the fresh-seed re-eval.
- Demo primacy (slow, demo-like driving): full-throttle share on straights and top speed against QSS after the demos are overwritten (about 800k).
- Alpha runaway (alpha > 0.5 for > 200k): report, do not freeze mid-run.

## 8. Code needed (rl-coder; ocd_first_lap untouched; all small)
1. **Setup reader** `rlsetup/ac/setup_file.py`: `read_setup_ini(path) -> ACSetup`. No whole-file reader exists: `car_probe/setups.py` has `parse_sections` (:224), `item_from_saved` (:239, one knob) and `template_defaults` (:245, 7 probe items only); `ACSetup` only writes (`saved_values`, `knobs.py:264`).
   Loops over `KNOBS`, decodes each left / right section (SHOW_CLICKS=2: index from MIN in STEP), raises if left != right, a value is outside setup.ini MIN..MAX or off the grid (`SetupBounds.load()`, `ItemBounds.problems`, :98-124) or outside the knob box (`ACSetup.__post_init__`), and returns a snapped `ACSetup`. Non-knob sections are returned as a report, not raised on (OPEN Q3).
   Tests `tests/test_ac_setup_file.py`: the committed file decodes to the section 2 values; `saved_values()` round trip; each failure raises; no accar-free skip needed (pure parsing).
2. **Named setup** `bcn_f1_best_ac` in `rlsetup/driving/setups.py` (`get`, :85-95): maps to the file path (repo-relative) and returns `read_setup_ini(...)`. Needed: with the sf70h_f1 name `bcn_f1_best` the AC corner-table build fails (`ac/qss.py:25`: `'SF70HF1Setup' object has no attribute 'snapped'`, reproduced today). Record the file sha256 in provenance.
3. **Preset** `bcn_ac_f4b` + `bcn_ac_f4b_smoke` in `train_config.py`, as `_monza_f1_m1` (:819) and `_monza_f1_m1_smoke` (:855), from `_bcn_f1_r6()` (:750): env = R6b's with car, setup, `max_brake_torque_Nm` (from `ac_env_config`, not hard-coded), `demo.brake_cap`, `retry.start_step=0`, `eval_laps=6`; warm as M1 with the extended `transfer_env_diffs` (section 3); `lr_decay` 1.0M-2.5M floor 0.01; `total_timesteps` 3.0M; `best` name `bcn_ac`; `second_eval` off; `escalate` e1 500k, e2 1.5M, `e2_max_fastest_s` 90.0 (QSS number taken from `ac/qss.py`, not typed); `checkpoint_interval=None`, `replay_buffer_save_every=100k`. Smoke: 150k steps, eval every 25k with 3 stochastic laps.
4. Test for the preset's env diff against `runs/mac/D2/bcn_f1_r6b/seed0/config.json` (exactly the six fields of section 3).

## 9. Before launch (sim-runner)
1. rlsetup tree clean (`strict_provenance` refuses a dirty one, `train.py:679`) and the AC config frozen: `gate_speed_mps` 85 m/s (commit 1c248b3) is in `AcCarConfig.digest()` and so in every cache key; `data/ac/replica_f1modell_v2.json` is untracked (record its sha256).
2. AC tests and the full suite with the -f1 PYTHONPATH green apart from the known failures.
3. Smoke passes: demo gate >= 0.8 on the AC env, prefill about 200k, `lr_scale` 1.0 at step 0, retries and crash factor on at step 0, env diffs exactly section 3, step-0 eval reproduces the zero-shot (off near 844 m), R6b sha unchanged. Measure steps/s on the AC backend.
4. Corner table: split 930 m inside U1's window. Footprint check of the IQP w3.0 line with the AC footprint (`scripts/sha_line_setup.py` `footprint_check`).
5. Spawn workers see the AC car (`rlsetup/driving/__init__.py` registers at import; T8 in `tests/test_acknob_processes.py`).

## 10. OPEN for Ibrahim (with my recommendation, not decided)
1. **Success thresholds**: gap <= 1.06 and >= 9/10 on fresh seeds (recommended), or R6b's 1.055, or M1's 1.046.
2. **Budget and gates**: 3.0M steps with the decay 1.0M-2.5M and E1 500k / E2 1.5M (recommended), or M1's full 6.5M.
3. **The saved file's non-knob sections**: FUEL=1 is below setup.ini's MIN 5 (replica fixes fuel at 55 L, 769.25 kg, `AC_CAR_knobs.md:146`), and BRAKE_ENGINE, MGUH_MODE, MGUK_DELIVERY, MGUK_RECOVERY, TYRES are not in F1MODELL's setup.ini (`check_text` over the whole file reports 6 problems; the 15 knobs pass). Accept (the reader checks and reports; the replica keeps its fixed data), or re-save the file?
4. **Demo prefill**: yes (recommended, zero-shot fails at T1 and M1 used it), or empty buffer as the lighter-touch test.
5. **Brake torque 7800 N m for this run**: if the in-game brake test later changes it, is a re-fine-tune of the driver acceptable?
6. **Split point**: keep 930 m, identical to R6b (recommended), or let the AC table split U1 at its last apex, 948 m.
7. **Name** of the run and of the named setup (placeholders `bcn_ac_f4b`, `bcn_f1_best_ac`).

## 11. Decisions (Ibrahim, 29 Nov 2026)
1. Success: gap <= 1.06 against 82.861 s and >= 9/10 clean on fresh seeds.
2. Budget: 3.0M steps, decay 1.0M-2.5M, E1 at 500k, E2 at 1.5M (90.0 s).
3. Non-knob sections of the saved file: accept and report (the reader is strict on the 15 knobs only; the replica keeps its fixed fuel).
4. Demo prefill: yes, as M1.
5. Brake torque: settled in game on 29 Nov (light-pedal runs, 7800 N m, high confidence; runs/windows/ac/car_probe_20261129_170656_analysis_summary.txt). Not open any more; `CALIBRATION_STATUS` in data.py should say so.
6. Split point: 930 m, as R6b (lead's default, the recommendation).
7. Names: run `bcn_ac_f4b`, setup `bcn_f1_best_ac` (lead's default).

## 12. Review (rl-architect, 29 Nov): CHANGES-REQUIRED (minor), folded in
- Code list adds: (5) register `bcn_ac_f4b` and `bcn_ac_f4b_smoke` in `PRESETS` (train_config.py:882-888); (6) brake-torque text in rlsetup/ac/data.py (:34, CALIBRATION_STATUS :101-102) per decision 5, text only (not in `physics_dict()`, caches stay valid).
- E2 threshold is the literal 90.0 in the preset (no AC QSS call at import time); a pre-launch check asserts 1.086 x QSS-on-line is about 90.0.
- Setup reader: resolve the .ini against REPO_ROOT (spawn workers), read and check once; it may import SetupBounds from rlsetup/assetto/car_probe/setups.py, which must be committed before launch (strict_provenance).
- Carry-over checked and fine: fixed obs scales, steer lock 0.314 vs 0.300 (+4.7 %), linear brake map, demo cap 0.603, cache keys carry car / brake / AC digest.
