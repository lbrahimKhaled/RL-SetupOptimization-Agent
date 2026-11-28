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
