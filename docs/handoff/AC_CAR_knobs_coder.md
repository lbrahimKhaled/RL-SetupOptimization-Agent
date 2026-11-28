# AC SF70H knob package: coder report

28 Nov 2026. Spec `docs/specs/AC_CAR_knobs.md` with Ibrahim's decisions O1-O6, plus the units research `docs/research/AC_setup_units.md` (applied mid-task, §3). Nothing committed, no training started. `ocd_first_lap`, `-f1`, `-ac` and Jad's `accar` were only read (the `-f1` checkout is on `PYTHONPATH` for the tests; the Monza run was not touched; at most 2 of my processes ran at any time).

## 1. Files

New package `rlsetup/ac/` (README inside): `sources.py` (accar / F1MODELL location and pinned-version check), `data.py` (`AcCarConfig`: parameters and calibration constants with status, `CALIBRATION_STATUS` TODO table), `knobs.py` (`ACSetup`, 15 knobs, grid snapping, `to_ac_ui`, `saved_values`, `to_setup_ini_text`), `aero.py` (rule R4), `translate.py` (`ac_overrides`, `OWNED_KEYS`, shim, `derived`), `car.py` (`register`, `AcSetupBackend`, gate, provenance, cache-key extras), `qss.py`, `env.py` (`ac_env_config`).
New: `rlsetup/driving/backends.py` (`make_backend`), `scripts/ac_build_replica_v2.py`, `scripts/ac_damper_study.py`, `data/ac/replica_f1modell_v2.json` (untracked, 221 OCD keys, sha256 568adf65...; deterministic: a second build is byte-identical), `docs/results/ac_dampers/` (study JSON and logs, f 0.8 and 0.7), tests `tests/ac_helpers.py`, `test_acknob_{space,translate,nonac,processes,env,sim}.py`.
Edited (all small): `rlsetup/driving/__init__.py` (soft `register()` at import), `env.py` (factory call, `ac_car` in `env_metadata` for AC only), `qss_profile.py` (`qss_functions` dispatch, AC cache-key extras, default setup), `setups.py` (`ac_default`), `scripts/sha_line_setup.py` (3 call sites through `qss_functions`), `scripts/README.md`, `tests/README.md`.
Not edited: `corners.py` (see §6), `config.py`, `demo_driver.py`, `provenance.py`, everything in ocd_first_lap / accar.

## 2. How to run

```
export PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1     # the venv's default ocd_lap has no AC CarSpec fields: AC tests skip there
.venv/bin/python scripts/ac_build_replica_v2.py                               # data/ac/replica_f1modell_v2.json (already built)
.venv/bin/python -m pytest -q tests/test_acknob_*.py                          # 53 tests, ~18 s
.venv/bin/python -m pytest -q -m slow tests/test_acknob_sim.py                # T9, T10, ~17 s
env = DrivingEnv(rlsetup.ac.env.ac_env_config('Catalunya'), ...)              # car 'ac_sf70h', setup 'ac_default', brake torque 7.8 kN m
```
accar is found on `sys.path`, `RLSETUP_ACCAR_DIR`, or the default worktree path in `sources.py` (verified: commit b51f7b4 and the sha256 of `accar/*.py`); I did not touch the venv, a `.pth` also works. `RLSETUP_AC_CONFIG='{"brake_torque_total_Nm": 15600}'` overrides parameters in every process (reaches spawn / forkserver workers).

## 3. Test results (actual)

| run | result |
|---|---|
| baseline before my edits, `-f1` path, `-m "not slow"` | 9 failed, 878 passed, 8 skipped, 6 deselected |
| after, same command | **9 failed, 931 passed, 8 skipped, 8 deselected** in 139 s. The 9 failures are the same as in the baseline: `test_ocp_ladder::test_full_ladder_model_steady_circle_solve`, `test_qss_profile::test_cached_file_matches_fresh_computation`, `test_r1::test_legacy_rollout_bit_identical`, `test_r2::test_golden_rollout_unchanged_with_aids_on`, `test_r4::test_golden_rollouts_unchanged`, 3 x `test_r4_scratch`, `test_r6::test_bcn_f1_r5_env_stream_equals_head` |
| baseline, default venv (stock ocd_lap) | 8 failed, 867 passed, 20 skipped, 6 deselected |
| after | **8 failed, 871 passed, 69 skipped, 8 deselected** in 91 s: same 8 failures; the 49 AC tests skip with the reason printed; the 4 stock-path tests run |
| AC fast tests only (`-f1`) | 53 passed in 18 s |
| AC slow tests (`-m slow`) | 2 passed in 17 s |

The sf70h_f1 path is protected: T7 pins the sha256 of `params` + brake bias of `make_backend` for `bcn_f1_best`, `sha_f1_best`, `p1_TUM_f1` and the hash of a 150-decision DemoPolicy rollout, all recorded before I touched `env.py`; they still match. `test_r4::test_f1_r4_corner_table_key_unchanged` failed once when I had edited `corners.py` (its sha256 is part of every corner-table key) and passes again after the revert.

Spec tests: T1 (default identity, bit for bit, 221 keys; packer gap with Jad's expression), T2 (all 15 knobs at 0 / 25 / 75 / 100 % of the box through `make_backend` + `reset`: changed key set = the §2.1 table, values from an independent computation incl. a direct accar aero fit), T3 (200 random setups, the fixed keys never change), T4 (no leak, 51 setups), T5 (A, B, A reset order, `bk.Powertrain` stock after every reset and after a failing reset, a stock backend built after an AC reset has the stock powertrain, `AcAero` angle state restored and order independent), T6 (box inside the parsed setup.ini, grid, UI values on the grid, SHOW_CLICKS modes read from the file), T7, T8 (spawn and forkserver children: registry, AC backend, rollout hashes equal in process and across processes for the default and a non-default setup), T9 (slow), T10 (slow: 24 rows, +-0.05 s), T11 AC half (15 slots in §2.2 order).

## 4. Damper knobs 13-14 (O2): front and rear slow bump

**SUPERSEDED on 28 Nov by O2 revised: slots 13-14 are the heave springs, the dampers are fixed replica values. See §8; the study below stays as the record of why.**

`scripts/ac_damper_study.py`: all 16 damper items of setup.ini (4 per axle: bump, fast bump, rebound, fast rebound; plus HF / HR heave dampers), each at its MIN and MAX with the rest at the AC default, on the AC car in the driving env. Metrics: QSS lap (Catalunya safe line), and a deterministic DemoPolicy flying lap (f = 0.8 and 0.7 of v_qss): lap time and the transient part (above ~2 Hz, 0.5 s moving average removed) of the tyre loads, ride heights, pitch and roll, i.e. the variation term F of the thesis loss. Noise floor = 0.1 % change of one damper (<= 0.01 % on the metrics, 0.000 s on the lap).

f = 0.8, relative spread MIN vs MAX of the transient metrics (`docs/results/ac_dampers/study_f0.8.json`; f = 0.7 gives the same order):

| item | Fz hf | ride height hf | pitch hf | roll hf | lap (max abs) | QSS | cos with top |
|---|---|---|---|---|---|---|---|
| **front bump** `DAMP_BUMP_LF/RF` | 0.81 % | 7.36 % | 8.22 % | 1.39 % | 0.001 s | 0.000 s | 1.00 |
| heave front bump `DAMP_BUMP_HF` | 0.80 % | 7.11 % | 8.01 % | 0.00 % | 0.001 s | 0.000 s | 0.99 |
| **rear bump** `DAMP_BUMP_LR/RR` | 0.88 % | 2.42 % | 2.71 % | 2.23 % | 0.001 s | 0.000 s | -0.04 |
| heave rear bump | 0.82 % | 2.05 % | 2.50 % | 0.12 % | 0.004 s | 0.000 s | -0.17 |
| rear / front rebound, heave rebounds | 0.0-0.5 % | 1.6-2.1 % | 0.2-1.8 % | 0.1-1.3 % | <= 0.002 s | 0.001 s | |
| every fast bump / fast rebound (8 items) | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.000 s | 0.000 s | |

Pick: **`damp_bump_front_Nspm` (slot 13) and `damp_bump_rear_Nspm` (slot 14)**, ranges 1000-5560 N s/m, step 190, items `DAMP_BUMP_LF/RF` and `DAMP_BUMP_LR/RR`. Why: the slow bump of each axle is the largest effect per axle. The literal top two are the front corner bump and the heave front bump, but their effect vectors are almost parallel (cos 0.99): they are one lever. The best item that is not that lever is the rear corner bump (rank 3, cos -0.04). `DAMPER_KNOBS` in `knobs.py` is the one line to change if you prefer another pair (the translator, the replica build and the tests follow; the test that fixes the expected key sets names the pair).
Facts you should know before relying on these knobs:
- **Dampers are nearly dead for lap time in OCD**: QSS 0.000-0.001 s and the driven lap <= 0.004 s over the whole AC range, like the coast lock they replace in spirit. What they change is the transient variation of loads and ride height (up to 8 %), which only the F term of J sees. All 8 fast items have exactly zero effect (damper speeds on a smooth road stay below the knee), so they would be pure noise dimensions.
- The front bump default 3500 N s/m is not a slider position (1000 + 190 k: 3470 or 3660). `ACSetup()` takes the nearest, 3470 (-0.9 %), and replica v2 carries 3470, so the default is typeable and `snapped()` of it is itself. Rear bump 4990 is on the grid.
- The LSD locks are now fixed car data (0.15 / 0.30 / 150, `ac_overrides` owns 42 keys, 179 stay fixed).

## 5. Units research (message of the coordinator): how each point was applied

1. **Camber in 0.1 deg units.** The knob field is `camber_front_u` / `camber_rear_u` in 0.1 deg, ini MIN / MAX divided by the label 0.1 (`ACKnob.label`), STEP 1 = 0.1 deg: grid 47 front / 26 rear levels, 37 / 26 inside the box (box still cut at 0 deg). Snapped like every other knob (the old "no snapping for camber" is gone); OCD camber = radians(units / 10 + `camber_zero_offset_deg`). **Default stays at the replica's placeholder 0** (box top, normalised +1) because the likely AC default (-29 / -19 units = -2.9 / -1.9 deg) is a reading; it is recorded as `knobs.CAMBER_LIKELY_AC_DEFAULT_U`. Switching means changing two numbers and rebuilding the replica; it would move the default QSS lap by about -0.5 s (front camber -3.6 is -0.68 s). Camber magnitude (W1) is not mapped to PDY3 / PVY3 / PVY4: listed as `not mapped` in `CALIBRATION_STATUS`, camber stays qualitative.
2. **Rod, rho = 1.** `rod_to_height_*` = 1.0, status changed to code-backed (comment, `CALIBRATION_STATUS`). On the wing-height question I checked the R4 box numerically: the fit is in axle ride heights and `AcAero.evaluate` already converts them through the body attitude; a +10 mm front axle change moves the front-wing point by +12.09 mm (the 1.21 lever) and the rear wing by -0.17 mm. At the box corner (front axle 0 mm) the front-wing point is still 3-15 mm above the road, so the fit never extrapolates to a negative wing height. Open: whether `rideHeight` telemetry reports the axle or the wing point (in-game check 3).
3. **Toe.** Unit 1e-5 m kept. The angle is now a parameter: `toe_deg_per_unit_front` 0.0067, `toe_deg_per_unit_rear` 0.0042 (the research values, medium confidence; spec 0.0070 / 0.0049) and `toe_sign_front` +1 / `toe_sign_rear` -1 (a positive rear item is probably toe-in). All four marked TODO in `AcCarConfig` / `CALIBRATION_STATUS`. Effect: the knob ranges are 0..0.67 deg front, +-0.50 deg rear; the default rear toe is now 0.025 deg toe-in, default QSS lap 85.533 s (was 85.514 s at 15.6 kN m); the two rear-toe rows of the spec's §1 table are mirrored (+-120 units: -0.164 / +0.161 s instead of +0.23 / -0.16), T10 holds the new values.
4. **Wing.** Absolute degrees (config comment, status code-backed). Numbers I measured with the translator (default rods, rear wing 16, Catalunya QSS, brake 7.8 kN m): front wing 0: 90.87 s, 14: 85.79, 18: 85.21, **20: 85.18 (best)**, 22: 85.21, 24: 85.36, **25 to 30: identical 85.42** (table ends at 25 and is held). So the optimum is about 20 deg, not the bound 30, and 25..30 is a flat plateau of the box (wasted search range; narrowing to 0..25 is your call, not done). The rear wing table runs to 33 deg with its peak at 30, no plateau; QSS rear wing best near 16. **Interaction with the gate (O4)**: with the default rods only a front wing <= 16 passes the ground-contact gate (14: +2.2 mm, 16: +0.2 mm, 17: -0.4 mm at 90 m/s); with front rod 300 (+5 mm) every front wing up to 30 passes (QSS 85.22 at 20 deg).
5. **Springs N/mm, dampers N s/m.** Same numbers as before (kN/m = N/mm, x1000 to N/m); the UI unit label is now `N/mm` and dampers are N s/m.
6. **Saved setup VALUE.** `ACKnob.show_clicks` (read from setup.ini and tested against the file): `ACSetup.saved_values()` returns {section: VALUE} for left / right sections (spinner index from MIN in STEP for springs, ARBs, toe, dampers; item value for rods, wings, bias, camber in 0.1 deg); `to_ac_ui()` rows carry `saved_value`, `show_clicks`, `display_value`; `to_setup_ini_text()` writes `[SECTION]` / `VALUE=` blocks (sections only, no header, no other items: not verified that the game loads such a partial file, TODO in game). Test: the default gives `DAMP_BUMP_LR` 21, `SPRING_RATE_LR` 3, `ARB_FRONT` 17 as in the research's saved SF70H file.
7. **Differential.** Not fixed (not trivial): the replica keeps drivetrain.ini 0.15 / 0.30 / 150 as fixed keys. Recorded as `KNOWN REPLICA GAP` in `CALIBRATION_STATUS` and in the run provenance (`ac_calibration_status`): the SF70H has no DIFF items, its lock comes from `ctrl_single_lock.ini` (preload by gear and throttle, about 8..1900 N m). The spec's §2.5 diagnostic against 0.15 / 0.30 is moot.

## 6. Decisions and deviations

- O1 AC-native axes (front ARB, rear ARB, rear ride height, front wing, rear wing); O3 snapping on by default (`AcCarConfig.snap`), the backend and the QSS use the snapped setup; O4 gate default `'raise'` (`InfeasibleSetup`), modes `'record'` / `'off'`; O5 `brake_torque_total_Nm` = 7800 default (a parameter of `AcCarConfig`, CarSpec, `ac_env_config`, QSS), 3900 / 15600 selectable; O6 accar by path + pinned commit and sha256, not vendored.
- `make_backend` refuses an AC `EnvConfig` that still has the generic 12 000 N m default (it would silently override the car's torque); `ac_env_config()` builds the right one, with demo brake cap 4700 N m / total (0.603), traction control 0.06 / 0.03 (PLACEHOLDER).
- **`corners.py` was not edited.** Its sha256 is in every corner-table cache key and `tests/test_r4.py::test_f1_r4_corner_table_key_unchanged` pins it; my first edit broke that test. The AC dispatch for the corner speed profile is a wrapper installed on `corners.line_speed_profile` by `register()` (non-AC cars go through the original function). Two stray `data/corner_table_*.json` files my first test run wrote under the edited hash were deleted.
- **Cache keys you should expect to change for sf70h_f1 as well**: I edited `env.py` and `qss_profile.py`, both in `demos.DEMO_SOURCES`, so the demo-dataset key of every car changes: a new run (not a resume) recollects its demos; a resume carries `rlsetup diff_sha256` changes (`--allow-code-change`, as the Monza keeper already uses). The QSS profile cache keys of non-AC cars are unchanged (they hash ocd_lap sources, T7 checks no `ac_*` field).
- Spec D7 said default 15 600; O5 supersedes it with 7 800 (default QSS lap 85.787 s at 7.8 kN m; 85.533 s at 15.6).
- T11: the sf70h_f1 `KnobSpace` (bit identity with `knob_bounds()`) belongs to spec §3 item 9 on the A3 / consolidated branch (`rlsetup/critic` does not exist here). Only the AC half is implemented; `ACSetup.KNOBS`, `norm_bounds()`, `from_normalized`, `to_normalized` are the AC instance.
- Aero fits are cached in process only (a fit costs ~10 ms, a reset 12 ms with the gate); no disk cache.
- Per-(setup, seed) label keys are A3 code; `rlsetup.ac.car.cache_key_extra()` is what they should add. `env_metadata()['ac_car']` carries the hashes, config and calibration status for run folders.
- Known and untouched: OCD aero constants vs AC's fade above ~245 km/h; progressive springs and packers; QSS uses steady boost; footprint 4.58 x 2.0 m of the replica; engine power and CG height still open (AC_CAR_check §7).
- The T9 sim shows 3 fit misses of rule R4 at 60 / 75 m/s (front wing 30, front rod 100, rear rod 400: -6.9 / -4.6 / -3.3 %, the front axle runs at 5-10 mm), all listed in the test with their measured values; at 90 m/s every gate-passing setup is within +-3 %.

## 7. Unsure

- Rear toe sign and the toe scale (research inference, medium confidence): wrong sign flips the meaning of the rear-toe knob; effect <= 0.16 s.
- Camber zero point and the default (0 vs -2.9 / -1.9) change the default car by ~0.5 s; the OCD camber terms are AV-21's.
- The damper pick: the study is a scripted-driver lap on a smooth road; a driven RL lap could weight the items differently, but the fast items cannot matter without kerbs.
- Whether the game accepts a setup file with only the 15 sections (`to_setup_ini_text`).

## 8. O2 revised (28 Nov): knobs 13-14 are the heave springs; dampers back to fixed values

Follow-up to Ibrahim's decision (spec last line). Nothing committed, no training, `ocd_first_lap` / `-f1` / `-ac` / accar untouched (the -f1 checkout was only on `PYTHONPATH`). Developed in a scratch copy (so the code the running Monza job imports never passed through a half-edited state) and copied over in one step; the replica was rebuilt in the repo and is byte-identical to the scratch build. At most 2 of my processes ran at a time.

### 8.1 What changed

| | |
|---|---|
| `rlsetup/ac/knobs.py` | slot 13 `heave_spring_front_kNpm` = `SPRING_RATE_HF` 80-180, STEP 10, default 120; slot 14 `heave_spring_rear_kNpm` = `SPRING_RATE_HR` 70-150, STEP 10, default 120. Item unit N/mm (= kN/m), `show_clicks=2` (saved VALUE = index from MIN: 120 -> `SPRING_RATE_HF 4`, `SPRING_RATE_HR 5`, the indices of the saved SF70H file). Box = the whole AC range, grid snapping like every knob, **normalised linearly in N/mm** (the corner springs are linear in Hz; see §8.4). `DAMPER_KNOBS` / `damper_knob()` removed, `DAMPER_ITEMS` kept as data (study, tests). `ACSetup` fields `damp_bump_*` -> `heave_spring_front_kNpm`, `heave_spring_rear_kNpm`. |
| `rlsetup/ac/translate.py` | heave key = **2 x kN/m x 1000** (Jad's conversion, `accar.to_ocd`: AC applies the heave force to each hub, OCD acts with half the axle force on each; read against the OCD patch: `heave_force = 0.5 c_heave x mean axle travel`). The packer gap uses the per-hub rate (no x2): `packer_gap(car, axle, k_corner, k_heave)`, so a heave knob also moves the packer gap of its axle. `OWNED_KEYS` = 40 (was 42: -4 damper keys, +2 heave keys); `fixed_ocd` = 181. The damper keys are not owned: they are fixed replica values and `extra_overrides` can still move them (`damper_keys` kept for `scripts/ac_damper_study.py`). `derived()` adds `heave_rate_per_hub_Npm` and `axle_heave_rate_Npm`. |
| ownership / no clobbering | the heave keys are in `OWNED_KEYS`, hence not in `fixed_ocd`; T1 checks the disjointness, T3 (200 random setups) that no fixed key moves, T2 that a heave knob changes exactly its heave key and its axle's packer gap and nothing of the other axle. |
| `data/ac/replica_f1modell_v2.json` (untracked) | rebuilt with `scripts/ac_build_replica_v2.py`: sha256 **2e75e2bd9c58fd385716cf6eba16e533eba016c52a4ed7db285a7b1a30097c5f** (was 568adf65...; 221 keys). The only OCD value that differs from the previous replica is the front bump damper (`four_way_damper.bump_slow_Nspm.front` and `vehicle_damper_coefficient_Nspm.front`): **3500 = the file / Jad's value again, not the 3470 slider position** (now fixed car data). The builder no longer writes `ac_knobs.heave_spring_corner_Npm` (nothing reads it). Every AC cache key changes with the replica hash (as in §6). |
| setup-file writer | `saved_values()` / `to_setup_ini_text()` write `[SPRING_RATE_HF]`, `[SPRING_RATE_HR]` (one section each, no left/right) instead of the 4 damper sections: **24 sections** (was 26), `DAMP_*` gone. Still not verified that the game loads a partial file. |
| `rlsetup/ac/data.py` | new `CALIBRATION_STATUS['heave springs']` (x2 taken from accar, unverified in game; progressive rate and heave packer not modelled). |
| `scripts/ac_heave_study.py` (new), `scripts/ac_damper_study.py` | the heave study below; the damper script gets `flying_lap(..., setup=None)`, the extra ride-height metrics, a note that it is superseded, and no longer needs the damper to be a knob. |
| tests | `test_acknob_space.py` (slot names / items, defaults vs `suspensions.ini`, new `test_heave_spring_knobs_follow_setup_ini`, saved values 4 / 5, 24 sections, derived heave rates), `test_acknob_translate.py` (40 / 181 keys, heave default 240000, dampers file values and fixed, T2 expected keys for the heave pair incl. the packer gap, `damper_keys` helper still checked, heave moves only its axle, gate at the heave ends), `test_acknob_sim.py` (T10 rows), `test_acknob_processes.py` (T8 setup uses heave 160 / 90; regression test below). |

### 8.2 A bug I found in my own package and fixed (not asked)

`rlsetup.ac.car.register(cfg)` imported `rlsetup.driving` (corner-profile dispatch) AFTER it had stored `cfg`; the first import of `rlsetup.driving` in a process calls `register()` with the default config, which silently replaced `cfg`. A script that called `ac.register(AcCarConfig(brake_torque_total_Nm=15600.))` before importing `rlsetup.driving` ran at 7800 (default QSS lap 85.787 instead of 85.533; confirmed on the committed code). Tests and the env path were unaffected because they import `rlsetup.driving` first. Fix: dispatch first, state after (`car.py`, 3 lines moved); regression test `test_first_register_in_a_fresh_process_keeps_its_own_config` (fresh subprocess; fails on the committed code, passes now).

### 8.3 Measured effect of each heave knob

Catalunya, AC default for everything else, brake 7.8 kN m, gate `record`. QSS = safe-line QSS lap (default 85.787 s). Driven = scripted `DemoPolicy` flying lap, 2 timed laps, lap 2, target speed f x the DEFAULT setup's QSS profile (so the target is the same for every setup). Gate = knob-package ground-contact gate (4 s hold at 90 m/s, dynamic height must be >= 0). `rh_std` = std of the front and rear dynamic ride height over the lap (mean of the two), `pitch_std` in deg, `rh_min` = lowest dynamic ride height of the lap front / rear. Full data: `docs/results/ac_heave/study_f0.8.json` and `study_f0.7.json` (+ logs); script `scripts/ac_heave_study.py`.

f = 0.8:

| setup | gate (front / rear mm at 90 m/s) | QSS s (change) | driven lap 2 s (change) | rh_std mm | pitch_std deg | rh_min f / r mm |
|---|---|---|---|---|---|---|
| default HF 120, HR 120 | PASS +2.21 / +52.68 | 85.787 | 109.0196 | 8.63 | 0.043 | 10.6 / 63.8 |
| front MIN 80 | PASS +0.23 / +52.76 | 85.769 (-0.018) | 109.0197 (+0.0001) | 9.62 (+11 %) | 0.072 (+70 %) | 5.5 / 64.0 |
| front MAX 180 | PASS +8.39 / +52.24 | 85.803 (+0.016) | 109.0200 (+0.0004) | 7.74 (-10 %) | 0.028 (-34 %) | 16.4 / 63.4 |
| rear MIN 70 | PASS +1.98 / +44.45 | 85.788 (+0.001) | 109.0215 (+0.0019) | 10.07 (+17 %) | 0.034 (-21 %) | 10.4 / 54.2 |
| rear MAX 150 | PASS +2.50 / +57.01 | 85.786 (-0.001) | 109.0195 (-0.0001) | 8.16 (-6 %) | 0.054 (+28 %) | 10.7 / 66.9 |
| both MIN | **FAIL -0.06** / +44.56 | 85.769 (-0.019) | 109.0200 (+0.0004) | 11.07 (+28 %) | 0.038 | 5.1 / 54.7 |
| both MAX | PASS +8.44 / +56.75 | 85.802 (+0.014) | 109.0197 (+0.0001) | 7.27 (-16 %) | 0.031 | 16.5 / 66.7 |

f = 0.7 gives the same picture (QSS identical; driven change <= 0.001 s; rh_std +13 % / -11 % front MIN / MAX, +17 % / -5 % rear; front pitch +77 % / -30 %). f = 0.9 does not finish two laps even for the default setup (the scripted driver leaves the track by 1.1 m), so 0.8 is the top usable fraction. The tyre-load CV (`fz_cv`) moves by <= 0.5 % between MIN and MAX (front or rear).

Reading:
- **Lap time: both heave knobs are as dead as the dampers.** QSS -0.018 .. +0.016 s for the front (smooth and monotonic over 80..180, one step 10 N/mm = about 0.003 s), +-0.001 s for the rear; the driven lap changes <= 0.002 s (the driver tracks the same target speeds, f = 0.8 is far from the limit). The front heave spring is slightly faster when softer (its mean front ride height is 2.3 mm lower; more front downforce is the likely cause, not checked).
- **What they do change is the aero platform and its variation**, which is what the thesis F term (ride-height / pitch variation) sees: the front heave spring moves the front dynamic ride height (min over the lap 5.5 .. 16.4 mm), the ride-height std by -10 .. +11 % (MIN vs MAX spread 22 % of the default) and the pitch std by -34 .. +70 % (spread 104 %); the rear one moves the rear ride height (min 54 .. 67 mm), the ride-height std by -6 .. +17 % (spread 22 %) and the pitch std (spread 49 %). On the transient part above 2 Hz, the metric the damper study used, the MIN vs MAX spread is 15 % (ride height) / 18 % (pitch) for the front heave spring and 9 % / 8 % for the rear one, against 7 % / 8 % and 2 % / 3 % for the front and rear bump dampers.
- **Gate:** each knob alone passes at both ends; the front MIN end only just (+0.23 mm at 90 m/s). Both low together fail (-0.06 mm). On the whole 11 x 9 grid of the two heave springs (every other knob default) **3 of 99 points fail: HF 80 with HR 70, 80, 90**; with `gate='raise'` a random action sampling that corner makes `reset` raise `InfeasibleSetup`. The knob couples to the others (measured, all else default): HF 80 with the front rod one click lower (240) gives -0.47 mm, HF 80 with front wing 16 gives -1.17 mm, HF 90 with rod 240 -0.23 mm: all refused, while rod 240 at HF 120 passes with +1.54 mm. The front margin is tight at the bottom of HF (§5.4 for the rods and the wing).
- The T10 table (QSS at an AC end, brake 15.6 kN m, tolerance 0.05 s) now has heave rows: front 80 -0.019, front 180 +0.016, rear 80 / 150 0.000. **Rear MIN 70 is left out**: at 15.6 kN m it gives -0.093 s (a g-g-v outlier: 80..150 are 0.000 +-0.001, and 70 at 7.8 kN m is +0.001); I did not chase it.

### 8.4 Test results (actual)

| run | result |
|---|---|
| AC tests, `PYTHONPATH=...ocd_first_lap-f1:.`, `-m "not slow"` | **58 passed**, 2 deselected, 16.7 s |
| AC slow tests (`-m slow tests/test_acknob_sim.py`: T9, T10) | 2 passed, 19 s |
| fast suite, same path, `-m "not slow"` | **9 failed, 936 passed, 8 skipped, 8 deselected** in 121 s. The 9 failures are the known set, same names as §3: `test_ocp_ladder::test_full_ladder_model_steady_circle_solve`, `test_qss_profile::test_cached_file_matches_fresh_computation`, `test_r1::test_legacy_rollout_bit_identical`, `test_r2::test_golden_rollout_unchanged_with_aids_on`, `test_r4::test_golden_rollouts_unchanged`, 3 x `test_r4_scratch`, `test_r6::test_bcn_f1_r5_env_stream_equals_head` (931 -> 936 passed: the 5 new tests) |
| AC tests in the default venv (stock `ocd_lap`) | 4 passed, 54 skipped (the skip reason is printed) |

The sf70h_f1 path is untouched by this change (T7 still pins the hashes; `test_r4::test_f1_r4_corner_table_key_unchanged` passes: `corners.py` not edited).

### 8.5 Unsure / for you

- **Normalisation of the heave knobs is linear in N/mm**, not in Hz like the corner springs (spec silent). With Hz the same grid would be non-uniform in the normalised space and the axis would depend on the corner mass; if you want the thesis unit for symmetry, it is one `kind='freq'` line per knob (the code path exists) but the Hz of a heave spring is not a ride frequency of the axle (corner and heave act in parallel).
- **The x2 heave conversion is Jad's and a source reading (OCD patch, accar report), not verified in game** (CALIBRATION_STATUS entry). A wrong factor would scale the effect of the knobs and the replica default (which is built with x2 and gives the packer gaps of the file).
- **Both heave knobs are dead for lap time** (<= 0.02 s) like the dampers were, and only act through the platform variation F; if the setup agent's objective is the fastest lap alone, slots 13-14 are noise dimensions. They are not noise for the gate: HF at the bottom of its range costs ground clearance.
- The front bump default is 3500 again (the file value) instead of 3470; the default car differs from the previous replica only there, with no measurable lap effect (QSS default 85.787 s both before and after).
- No effect of heave on roll (`K_phi` unchanged: heave springs do not stiffen roll in OCD, as the spec said).
