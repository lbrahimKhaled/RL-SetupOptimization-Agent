# AC SF70H replica (Jad) vs the real AC files (F1MODELL): feasibility and verification

27 Nov 2026. Coder report. Nothing in `ocd_first_lap`, `ocd_first_lap-f1`, `rlsetup` or `tests` was edited; nothing was committed.
Everything below was measured by running code. Throwaway scripts and outputs: `runs/ac_car_check/` (gitignored).

- Replica code: Jad's `accar` package, `ocd_first_lap-ac` worktree, commit b51f7b4 (`origin/ac-sf70h-car`), unchanged.
- Native module: the existing Oct-25 `ocd_native` (symlink shared by all worktrees). It accepted all 217 replica parameters including heave, four-way damper and packer keys, so no rebuild was needed.
- Source data: `/Users/ibrahimkhaled/Downloads/F1MODELL`, read-only. It is byte-identical to the tracked `data/F1MODELL` (`diff -rq`).
- Python: `.venv/bin/python -I`, with `ocd_first_lap-ac` first on `sys.path`.
- Cache copy: I copied `results/Catalunya` and `results/Monza` (safe-line caches) from `-f1` into `-ac/results/` (git-ignored; the `-f1` originals were only read).
- CPU: at most 2 of my processes at any time. The Monza run was never touched.

## 0. Answer in one screen

**GO** for the corrected replica (`runs/ac_car_check/replica_f1modell.json`) as the car of the next *driving-agent* stage. **NO-GO** for the setup-agent stage until an AC knob translator exists.

| Question | Result |
|---|---|
| Is F1MODELL the same car data as Jad's folder? | Yes. Jad's code forced onto his scrambled-file path reproduces his `replica.json` from F1MODELL's contents exactly (217/217 OCD parameters, car_spec, setup, env, powertrain). |
| Are F1MODELL's names trustworthy? | Yes (§1.1): 40/40 controller tables fit the input named in their ini, power/ERS/tyre files are the right type. |
| Jad's parameters vs the files | 77 numeric checks (own parser, not his code): **0 mismatches**. The only error is the aero curve assignment: 13 of 217 OCD parameters change (§1.2). |
| Corrected aero | CzA 3.696 → **3.475 m²** (−6.0 %), front share 45.7 → **50.5 %**, CxA 1.376 → 1.355 m². The "front share = weight share" balance check was a coincidence. |
| Loads and drives | Yes, both replicas. Top speed 338.9 km/h (open loop). Env throughput is about the same as sf70h_f1. |
| Subprocess vec env and the global `Powertrain` patch | Safe only if every AC env runs in its own process and the patch is applied inside each worker (forkserver and spawn children start unpatched). Unsafe in a mixed process (§2.3). One-line fix: restore the class after reset. |
| Determinism | Bit-identical: open loop (in process and across processes), and a 2-lap env run (6216 decisions) (§3). |
| QSS safe line, Catalunya / Monza | corrected 85.41 / 85.71 s; Jad's 85.79 / 86.05 s; sf70h_f1 default setup 87.82 / 90.95 s (§4). |
| Scripted demo driver on Barcelona | Clean up to f = 0.8 × v_qss on both lines; best clean deterministic lap 108.7 s (path) / 108.1 s (IQP w3). Demo clean rate 0.85 (noise 0.05) / 0.95 (0.025) on the safe line: same as sf70h_f1 (§5). |
| The 15 knobs | 3 direct (brake bias, 2 cambers), 10 converted, 2 with no AC counterpart (the two LSD locks). With Jad's glue only brake bias and the two toes act: the other 12 are overwritten by `overrides` (§6). |

Largest remaining uncertainties (all measurable with 3 short in-game tests, §7): **engine power** (758 kW replica vs about 530 kW if `ctrl_turbo0.ini` is the boost target: +2.7 s Barcelona, +5.1 s Monza), **brake torque** per wheel or per car (+5.4 s if per car), **CG height** (+2.4 s if the file comment is meant). Brake torque is OPEN item PROJECT_CONTEXT §11.6, so it is Ibrahim's call.

## 1. Verification of the replica against F1MODELL

### 1.1 Method and checks

1. `build_f1modell.py`: Jad's `AcCar(F1MODELL)` + `build_replica()` unchanged. It detects `scrambled = False` and reads every curve by name. Output: `replica_f1modell.json`.
2. `reproduce_jad.py`: same code with `scrambled` forced to True, i.e. his shape-recognition path run on F1MODELL's contents. Result: **0 of 217 OCD parameters differ from `replica.json`**; `car_spec`, `setup`, `env`, `powertrain` identical. So F1MODELL holds exactly the data he converted.
3. `names_consistency.py`: is F1MODELL itself consistently named? For every ini that feeds a `.lut` from an `INPUT=`, the table's x range fits the input (GAS/BRAKE 0..1, GEAR 0..8, SPEED_KMH ≥ 200, STEER −1..1): **40 of 40**. `power.lut` is the engine hump (peak 146 Nm at 10000 rpm); `kers_torque*.lut` never rise (182 / 90 Nm); 10/10 wear tables (km vs % grip) and 10/10 thermal tables (°C vs 0..1) are plausible. A shifted folder would fail most of these. F1MODELL has Jad's 120 names plus an empty `suspension_graphics.ini`.
4. `verify_report.py`: independent re-computation of every numeric REPORT row from the raw files with a separate small parser.

### 1.2 Matches (77 checks, 0 mismatches against Jad's values and against the F1MODELL build)

All non-aero rows reproduce exactly:

- mass 728 + 55 L × 0.75 = 769.25 kg; wheelbase 3.58; CG at (1 − 0.4559) × 3.58 = 1.9479 m; CG height 0.2625; track widths; hub masses; body inertia (box formula).
- tyre radius, vertical rate, spin inertia; rolling resistance at 60 m/s; FNOMIN = FZ0; PDY1/PDY2/PDX1/PDX2 as the line fit of `DY_REF (Fz/FZ0)^(LS_EXPY−1)` for the default compound (index 1, SuperSoft).
- corner springs; ARB × 2; dampers (4 values + knee) per axle; heave springs and dampers × 2; packer gaps (range − static compression); bump-stop rates.
- LSD 0.15 / 0.30 / 150; 8 gears + final 4.42; limiter, shift points, inertias; turbo parameters; `power.lut` (32 points); brake 4 × 3900 N·m; front share 0.54; steer lock 180/10 = 18°.

### 1.3 Mismatches: aero only (13 of 217 parameters)

Jad's by-balance identification of the front/rear wing pair is **confirmed** (4/4 curves equal the names). But 4 curves he rated "sure" were wrong, and 7 "little effect" ones differ:

| Role | Jad's choice (content now sitting in F1MODELL file) | Verdict |
|---|---|---|
| `height_frontwing_CL` | content of `height_diffuser_CL.lut` | wrong ("sure") |
| `height_diffuser_CL` | content of `height_diffuser_rear_CD.lut` | wrong ("sure") |
| `height_diffuser_rear_CL` | content of `height_frontwing_CL.lut` | wrong ("sure") |
| `wing_monkey_AOA_CL` | content of `wing_body_AOA_CL.lut` | wrong ("sure"); this one matters most |
| `wing_body_AOA_CL`, `height_diffuser_CD`, `height_frontwing_CD`, `height_diffuser_rear_CD`, `wing_diffuser_AOA_CD`, `wing_monkey_AOA_CD`, unused `wing_controller_gas` | swapped among look-alikes | "little effect", confirmed small |

Effect at 200 km/h, default angles 14 / 16, static ride heights 45 / 90 mm:

| | Jad | F1MODELL (by name) |
|---|---|---|
| CzA front + rear = total | 1.690 + 2.006 = 3.696 m² | 1.755 + 1.720 = **3.475 m²** |
| front share of downforce | 45.7 % | **50.5 %** |
| CxA | 1.376 m² | 1.355 m² |
| monkey seat lift | 0.324 m² | **0.030 m²** |
| CzA per front wing / front diffuser / each rear diffuser | 0.576 / 0.605 / 0.304 | 0.595 / 0.612 / 0.318 |
| polynomial fit error (front / rear, max) | 0.106 / 0.114 m² | 0.041 / 0.007 m² |
| DRS-open CzA | 3.216 | 2.995 |

Changed OCD keys: `aerodynamics.c0, c1_F, c1_R, c2_F, c2_R, c4, a0, a1_F, a1_R, a2_F, a2_R, a4, c_d`. Jad's README argument that "front share 45.7 % = weight share 45.6 % is hard to get by accident" is withdrawn by the data: the true number is 50.5 %.

### 1.4 Which "estimated / unverified" REPORT items F1MODELL settles

| REPORT item | Before | Now |
|---|---|---|
| 26 aero curve files | estimated by shape | **settled by name**, replica corrected (§1.3) |
| engine / MGU-K / coast torque curves | by shape | **settled**: `power.lut`, `kers_torque.lut`, `kers_torque_coast.lut`; identical to what he used |
| tyre force curves: which belong to this car | "headed = this car" guess | **settled**: only `modern_F1.lut` (CF 29) and `modern_F1_front.lut` (CF 18) carry `[VALUES]`; the other three (`evotek_tires`, `modern_gtslicks_tyres`, `modern_street_tyres`) are referenced by nothing in the folder |
| tyre curves: lateral vs longitudinal, front vs rear | UNVERIFIED | **still open** (below) |
| turbo torque law | read from comments | the `engine.ini` comments confirm `T = T·(1 + boost)` and that boost peaks at REFERENCE_RPM at full pedal; the exact pedal^GAMMA and lag form stay from reimplementations |
| CG height 0.2625 | estimated | **still open**: the file comment literally says "Front Wheel Radius + BASEY = front CoG" = 0.406 m; Jad's reading (R − BASEY, agrees with the ride-height pickups) gives 0.2625 m |
| brake torque 4 × 3900 | assumed | **still open** (no file says per wheel or per car) |
| body inertia, roll centre, camber 0, ride heights 45/90 mm, fuel density | estimated / placeholder | unchanged; F1MODELL has the same keys, nothing new |

**New finding, not in Jad's replica: `ctrl_turbo0.ini`.** F1MODELL ships a boost controller: `CONTROLLER_0` maps rpm to 0 / 1.5 / 2.0 / 3.0 (peak at 7000–8000 rpm) / 2.47 (10000) / 2.0 (12000), and `CONTROLLER_1` multiplies by a gear factor (0.75, 0.81, 0.93, then 1). Jad's FILE_MAP listed it ("turbo controller, probable") but `powertrain.py` does not use it. If AC applies it as the boost target (my reading, unverified), the combustion engine peaks at **531 kW**, not 758 kW (`turbo_ctrl_variant.py`):

| rpm | 8000 | 10000 | 12000 | 14000 |
|---|---|---|---|---|
| crank power, Jad's boost law [kW] | 512 | 673 | 758 | 523 |
| crank power, `ctrl_turbo0.ini` [kW] | 466 | 531 | 516 | 356 |

Safe-line QSS then goes 85.41 → 88.14 s (Catalunya) and 85.71 → 90.83 s (Monza), QSS top speed 340 → 309 km/h. For reference sf70h_f1's engine is 575 kW.

Tyre-curve ambiguity evidence and sensitivity: the CF-29 curve peaks at 4.24° slip angle; with the tyre's flex (1.88° at the front's reference load) that is 6.12° against `FRICTION_LIMIT_ANGLE` 6.1° (rear 6.31° against 5.8°). The CF-18 curve peaks at slip ratio 0.12, equal to `SLIP_RATIO_LIMIT=0.12` of `[ABS]` in `electronics.ini`. Both support Jad's assignment (lateral = CF 29, longitudinal = CF 18, both axles) but neither is proof, and the file name `modern_F1_front` suggests a front/rear split. The QSS barely moves, because both curves share C, E and peak force; line holding does:

| Variant (corrected replica) | QSS Catalunya safe line | demo lap f = 0.8 | max line error at f = 0.8 |
|---|---|---|---|
| base: lat CF 29 / long CF 18, both axles | 85.41 s | 108.69 s | 0.79 m |
| swapped (lat 18 / long 29) | 85.48 s | 108.57 s | 1.20 m |
| front axle CF 18 (lat + long), rear CF 29 | 85.85 s | 109.02 s | 1.73 m |

All three lap cleanly at f ≤ 0.8 (`demo_variants.py`).

## 2. Does it load and drive in our env stack

### 2.1 Load and open loop
`load_drive.py`: both replicas build through `accar.ocdlap_glue.build` and drive. Full pedal from 5 m/s: 42 km/h at 1 s, 83 at 2 s, 211 at 5 s, 281 at 8 s, top speed **338.5 km/h (Jad) / 338.9 km/h (corrected)**, 8th gear; full brake from there stops in 119 m / 3.2 s. 40 s of simulation costs 0.2 s wall.

### 2.2 Through `DrivingEnv` (throwaway glue `ac_env.py`)
Works with the following four things done outside the repo's code (this is also the list of what the repo must do, §2.4):

1. `cars.CARS['ac_sf70h'] = CarSpec` (DemoDriver, `steer_lock_rad` and QSS resolve the car by name).
2. `rlsetup.driving.env.OCDBackend` replaced by a factory that returns Jad's `AcBackend` with `overrides=replica['ocd']`.
3. QSS profile built outside `qss_profile.compute` and passed as `qss=`.
4. Setup passed as an object (`setup=`), not by name.

Same-process sanity: the control (sf70h_f1, nothing patched) reproduces the Monza-probe numbers (Barcelona f = 0.8 laps 110.99 / 110.59 s against 111.2 / 110.5 s in `docs/handoff/MONZA_probe_coder.md`; QSS 84.738, 80.099 and Monza 89.223, 86.542 against 84.742, 80.111, 89.22, 86.54).

### 2.3 Is the global `ocd_lap.backend.Powertrain` patch safe with the subprocess vec env? (`patch_safety.py`)

| Test | Result |
|---|---|
| Same process: after an `AcBackend.reset()`, a stock `OCDBackend(powertrain='engine', car='sf70h_f1')` | gets **`AcPowertrain`** (the patch is never undone; the stock backend never calls `set_pedal`, so its boost stays 0: wrong engine) |
| Child process, `forkserver` (our `DEFAULT_START_METHOD` on Mac) | starts with stock `Powertrain` |
| Child process, `spawn` (Windows) | starts with stock `Powertrain` |
| Child process, `fork` | inherits `AcPowertrain` |
| Two replicas interleaved in one process | no interference: each backend instance keeps its own class |

Verdict: **safe for the current training layout** (SubprocVecEnv workers, one AC env per worker, `AcBackend.reset` applies the patch inside the worker). It is **not safe** anywhere a process mixes AC and non-AC engine backends (main-process eval env, QSS or demo code that builds a stock `engine` backend after an AC reset). It also depends on the worker being able to import `accar`, which lives on a branch of `ocd_first_lap`, not in this repo. Easy hardening, inside the glue, no `ocd_lap` edit: in `AcBackend.reset` save the module attribute, set it, call `super().reset`, restore it in `finally`.

### 2.4 What our code must change (not implemented)

1. **Car registry**: `EnvConfig.car` is a string resolved by `cars.get` in `env.py`, `demo_driver.py`, `qss_profile.py`, `corners.py`. Add a loader that builds the CarSpec from the replica JSON and registers it in every process (main, forkserver workers, demo workers, eval).
2. **Backend factory**: `DrivingEnv.__init__` hard-codes `OCDBackend(powertrain='engine', max_brake_torque_Nm, car, ers)`. It needs a hook (by car name or a config field) returning `AcBackend` with `overrides=replica['ocd']`. Without `overrides`, the setup translation overwrites the replica's springs, ARBs, dampers, heave, aero, camber, LSD and CG height.
3. **QSS**: `qss_profile.compute`, `line_lap_time`, `corners.py:111`, `scripts/sha_line_setup.py` call `qss_lap.measure_ggv/lap_time(car=...)` with no `overrides` and with `qss_lap.machine_limit`, which imports the stock TUM `Powertrain` at module level (the backend patch does not reach it). Needed: `overrides` plumbing and an engine-limit function. `ac_common.qss_line` does it in 20 lines from public pieces, so no `ocd_lap` edit. Also pass `speeds=(15..90)`: Jad's CarSpec leaves `qss_speeds` at 15..75 and `qss_dyn_model_exp` at 1.0 (sf70h_f1 uses 2.0).
4. **Setups**: `setups.get(name)` needs an AC named setup (Setup with `brake_bias_front` 0.54, `final_drive_ratio` 1.0).
5. **Cache keys and provenance**: `qss_profile.cache_key` and the demo key hash the car *name* only. Add sha256 of `replica_f1modell.json`, of `F1MODELL`, and of the `accar` sources, or a changed replica silently reuses stale QSS, corner and demo caches.
6. **Config defaults for this car**: `max_brake_torque_Nm` 15600 (the env passes 12000 explicitly, overriding the spec); demo traction control 0.06 / 0.03 was tuned for sf70h_f1's Fx peak at κ 0.075–0.081, the AC longitudinal curve peaks at 0.12 (conservative, not wrong); `DemoConfig.brake_cap` 0.3 is 4.7 kN·m here.
7. **Importability**: `accar` and the replica must be reachable in forkserver/spawn workers (vendor into this repo or a `.pth`).

## 3. Determinism (`determinism.py`, `determinism_env.py`)

| Test | Result |
|---|---|
| 60 s open-loop run (seeded random steering and pedal blocks; 93–95 gear shifts, boost 0 → 3.4, a spin to negative speed), hashed every 20 ms step + telemetry, twice in one process | identical, both replicas |
| Same script in two separate processes | identical hashes |
| Corrected replica after Jad's replica in the same process | identical (no cross-talk through the global patch) |
| `DemoPolicy` flying lap f = 0.7, 2 laps (6216 decisions; hash of actions, observations, rewards), twice in a process and in two processes | identical; lap times 122.781 / 122.797 s |

Remaining nondeterminism: none found on this machine. The AC powertrain is plain float64 numpy, no threads. Not tested: other CPUs or OSes (Windows build), where libm differences could change low bits.

## 4. QSS laps (`qss_compare.py`)

Procedure, identical for every row: g-g-v measured at 15, 30, 45, 60, 75, 90 m/s on OCD with the car's `overrides`; TUM `calc_vel_profile`, friction-ellipse exponent 2.0 (sf70h_f1's value), ERS off, brake torque 15.6 kN·m (AC) / 15.0 (sf70h_f1), setup = each car's default (AC: Jad's replica setup). The AC engine limit is the best-gear full-pedal force with steady boost (`full_throttle_axle_force`); the sf70h_f1 rows use the stock TUM engine. My procedure reproduces `qss_lap.lap_time` to the digit for sf70h_f1 (87.8212 and 90.9547 s).

| Car | Catalunya safe line | Catalunya IQP w3 | Monza safe line | Monza IQP w3 |
|---|---|---|---|---|
| AC, Jad's replica.json | 85.79 | 80.89 | 86.05 | 83.01 |
| **AC, corrected (F1MODELL)** | **85.41** | **80.52** | **85.71** | **82.78** |
| AC corrected, tyres swapped (lat 18 / long 29) | 85.48 | 80.58 | 85.77 | 82.76 |
| AC corrected, front CF 18 / rear CF 29 | 85.85 | 80.87 | 85.93 | 82.99 |
| sf70h_f1, default setup | 87.82 | 83.08 | 90.95 | 88.21 |
| sf70h_f1, `bcn_f1_best` (tuned for Barcelona) | 84.74 | 80.10 | 89.22 | 86.54 |
| AC corrected, `ctrl_turbo0.ini` as boost target | 88.14 | – | 90.83 | – |
| AC corrected, CG 0.4075 m (file comment) | 87.80 | – | 87.47 | – |
| AC corrected, brake 7.8 kN·m total | 85.75 | – | 86.02 | – |
| AC corrected, brake 3.9 kN·m total (MAX_TORQUE = whole car) | 90.82 | – | 90.33 | – |

Reading: the corrected replica is 0.4 s faster than Jad's (lower drag and a better height-table mix outweigh the 6 % downforce loss). At default setups it is 2.4 s (Barcelona) and 5.2 s (Monza) faster than sf70h_f1: more power (758 vs 575 kW, top speed 340 vs 300 km/h) and lower drag. Its setup is not tuned. Jad's 84.12 s Monza figure is not comparable (his own line and pipeline).

g-g-v (corrected, `ggv_ride.py`): lateral 1.86 / 2.32 / 2.90 / 3.62 / 4.39 / 5.19 g at 15 / 30 / 45 / 60 / 75 / 90 m/s; braking 1.82 / 2.12 / 2.60 / 3.03 / 3.69 / 4.25 g; traction 1.20 / 1.44 / 1.80 / 2.29 / 3.02 / 2.99 g (sf70h_f1: lateral 1.75 → 5.97 g, braking 1.85 → 4.10 g, traction 1.46 → 5.24 g).

## 5. Scripted demo driver on Barcelona (`demo_laps.py`, `demo_rate.py`, `demo_fail_sites.py`)

Same `DemoPolicy`, same env, same seeds, `Catalunya`. Deterministic flying laps (evaluation start, 2 timed laps), traction control 0.06 / 0.03 (sf70h_f1's tuning, not retuned):

| f × v_qss | AC, safe line | AC, IQP w3 line | sf70h_f1 (bcn_f1_best), safe line | sf70h_f1, IQP w3 |
|---|---|---|---|---|
| 0.5 | 171.57 / 171.56 | 170.59 / 170.58 | 170.03 / 170.03 | 169.07 / 169.07 |
| 0.6 | 143.08 / 143.09 | 142.27 / 142.28 | 141.83 / 142.07 | 141.07 / 141.10 |
| 0.7 | 122.78 / 122.80 | 122.10 / 122.12 | 123.19 / 123.18 | 122.37 / 122.42 |
| 0.8 | **108.81 / 108.69** | **108.18 / 108.06** | off track at 2923 m (lap 1 112.35) | 110.99 / 110.59 |
| 0.9 | off at 1141 m | off at 847 m | off at 838 m | off at 842 m |

Max line error at f = 0.8: 0.79 m (safe line), 0.59 m (IQP w3). Best clean lap 108.06 s = 1.34 × the IQP-line QSS (80.52 s).

Demo clean rate, 40 episodes per cell, the training start distribution (random s0 and settle), f ~ U(0.5, 0.8), the usual noise `(σ, 0.1, 0.1)`. The gate in `DemoDataConfig` is 0.8:

| Line, steering noise | AC corrected | sf70h_f1 control |
|---|---|---|
| safe line, 0.05 | 34/40 = **0.85** | 34/40 = 0.85 |
| safe line, 0.025 | 38/40 = **0.95** | 38/40 = 0.95 |
| IQP w3, 0.05 | 20/40 = 0.50 (19 off track, 1 wrong way) | 18/40 = 0.45 |
| IQP w3, 0.025 | 34/40 = **0.85** | 29/40 = 0.725 |

The identical counts on the safe line are a coincidence: the failing episodes differ (AC 7, 14, 18, 19, 26, 30; sf70h_f1 9, 14, 18, 26, 32, 36) and all sit at f ≥ 0.74. Three AC failures are at s ≈ 1130 m (a repeatable weak spot at the highest speed fractions). Throughput: 40 demo episodes take 54 s (AC) and 60 s (sf70h_f1), so the Python powertrain costs nothing visible.

## 6. The 15 setup knobs vs `setup.ini`

F1MODELL's `setup.ini` has **no differential item, no gear/final-drive item** (`USE_GEARSET=0`), wings per corner (0–30), springs, heave springs, ARBs, rod lengths (ride heights), packers, 4 × 4 corner dampers + 2 × 4 heave dampers, camber, toe, 4 tyre pressures, fuel, brake bias, brake power. Numbers use the corrected replica (corner sprung mass 155.4 kg front, 186.8 kg rear; `knob_map.py`).

| Knob (OCD bounds) | AC setting and range | Class | AC range in knob units / default | Notes |
|---|---|---|---|---|
| `ride_freq_front_hz` (2.5–8) | `SPRING_RATE_LF/RF` 40–80 kN/m, step 10 | converted (K = m(2πf)²) | 2.55–3.61 Hz, default 2.55 | AC covers 2.55–3.61 Hz of the knob's 2.5–8 Hz; the rest is unreachable in AC |
| `ride_freq_rear_hz` (2.5–8) | `SPRING_RATE_LR/RR` 15–50, step 5 | converted | **1.43–2.60 Hz**, default 2.02 | **the knob's lower bound 2.5 Hz is at the top of AC's range**: AC's default is outside the knob |
| `roll_stiffness_Nm_per_rad` (1.5e5–1.5e6) | `ARB_FRONT` 30–100 kN/m, `ARB_REAR` 5–30 kN/m (+ springs) | converted (c = 2k, K_φ = bars + ½K_w t²) | default 303 545; AC range 167 811–517 922 | |
| `roll_stiffness_front_share` (0.35–0.80) | same | converted | default 0.763; AC range **0.51–0.93** | bound 0.80 cuts AC's top, bound 0.35–0.51 is unreachable in AC |
| `ride_height_front_m` (0.02–0.08) | `ROD_LENGTH_LF/RF` 100–500 (front rod 25 mm ↔ 45 mm in game) | converted, **calibration needed** | in-game 45 mm | unit and rod → height ratio not in the files |
| `rake_m` (0–0.10) | `ROD_LENGTH_LR/RR` −300…400 (rear 0 ↔ 90 mm in game) | converted, **calibration needed** | 45 mm | |
| `aero_level`, `aero_front_share` | `WING_1/2` (front) and `WING_3` (rear) 0–30°, default 14 / 16 | converted, 2-D nonlinear map via `AcAero` | CzA **2.35–3.91 m²**, front share **0.29–0.62**, CxA 1.19–1.93 (200 km/h) | default CzA 3.47, share 0.505. Not a level/share pair: two angles; the corners are (fw, rw) = (0,0): 2.35 / 0.37; (30,0): 3.32 / 0.61; (0,30): 2.91 / 0.29; (30,30): 3.88 / 0.52 |
| `brake_bias_front` (0.45–0.70) | `FRONT_BIAS` 52–68 %, step 1 | **direct** | default 0.54 | |
| `camber_front_deg` (−4–0) | `CAMBER_LF/RF` −3.6…+1 | **direct** in units and sign | | offset unclear: file `STATIC_CAMBER` −3.0 vs about 0 read in game; the replica uses camber 0 (placeholder: OCD has no camber gain) |
| `camber_rear_deg` (−3–0) | `CAMBER_LR/RR` −2.5…0 | direct | | same caveat |
| `toe_front_deg` (−0.5–0.5) | `TOE_OUT_LF/RF` 0–100 | converted, unit unverified | default toe-out about 0.35° if the unit is 0.01 mm and the arm 0.081 m (my rough reading) | **front toe-in is not possible in AC** (min 0) |
| `toe_rear_deg` (−0.5–0.5) | `TOE_OUT_LR/RR` −120…120 | converted, unit unverified | default about 0.03° | |
| `lsd_lock_drive` (0–1) | none | **no counterpart** | fixed 0.15 | drivetrain.ini POWER, not in `setup.ini` |
| `lsd_lock_coast` (0–1) | none | **no counterpart** | fixed 0.30 | COAST (also no effect in OCD today) |

Through Jad's glue (`patch_safety.py`, each knob moved to 75 % of its range): **only `brake_bias_front` and the two toes change anything**; the other 12 changed 0 OCD parameters, because `OCDBackend.reset` applies `overrides=replica['ocd']` after `translate()`. For the setup-agent stage the replica's overrides must not cover the keys the knobs control, and an AC translator (knob → OCD parameters for this car, with its own `setup_cls` bounds) is needed. That also changes the meaning of the [−1, 1] normalisation the C-series critics were trained on (their inputs are scaled by `ocd_lap.car_setup.KNOB` bounds).

AC setup items not covered by the 15 (the OCD knobs outside the 15 are dampers 4, heave 3, packers 2, final drive, LSD preload): four tyre pressures (6–28 psi, dropped by Ibrahim's decision); corner damper bump / fast bump / rebound / fast rebound for 4 corners and heave dampers HF/HR (1000–6560 and 500–3380 N·s/m, steps 120–190); heave springs HF 80–180 / HR 70–150 kN/m; bump-stop rate 150–250 and packer range 20–80 / 40–150 mm; fuel 5–133 L; brake power 80–100 %; left/right differences for wings, springs, dampers, rods, camber, toe (left = right by decision); the two front wings separately. Not in `setup.ini`, fixed in the car data: differential (POWER 0.15, COAST 0.30, PRELOAD 150), gear ratios, ERS strategy (`ctrl_ers_0…6`, default controller 1), engine-brake map (`COAST_SETTINGS`, default 9).

## 7. Risks, and the tests that settle them

| Risk | Size (measured) | How to settle |
|---|---|---|
| Engine power: Jad's boost law vs `ctrl_turbo0.ini` | 758 kW vs 531 kW; QSS +2.7 s (Catalunya), +5.1 s (Monza), top speed 340 vs 309 km/h | AC: full throttle from 100 km/h, 15 s, speed vs time (and top speed). One test |
| Brake torque per wheel or per car | 3.9 kN·m total gives braking 1.4 g (not F1-like) and +5.4 s; 7.8 kN·m +0.3 s | AC: one hard brake from 300 km/h. **OPEN item §11.6, Ibrahim decides** |
| CG height: 0.2625 (R − BASEY, agrees with ride-height pickups 0.275 / 0.247) vs 0.4075 (file comment R + BASEY) | +2.4 s Catalunya, +1.8 s Monza | AC: steady circle or weight transfer; or Jad's source for BASEY |
| Turbo lag is a hidden state: time constant 1.88 s (up), 2.14 s (down); pedal 0.9 gives 65 % of full torque, 0.8 gives 44 %, 0.7 gives 33 % | the driver sees no boost; the R6 throttle remap and the demo traction control were designed for an almost linear pedal | decide `turbo='ac'` (default, what I tested), `'steady'` (no lag, same pedal^5.75) or `'linear'`; a design call for the architect |
| Aero fit box: front ride height in OCD at 90 m/s is **−2.7 mm** (fit box 25–65 mm), at 75 m/s 14.7 mm | at 90 m/s the polynomial gives CzA 3.82 vs AC's own model 3.38 (+13 %); at 75 m/s +2 %; at ≤ 60 m/s equal. Progressive springs and heave packers are not modelled, so AC's real car sits higher | `aero_fit_extrap.py`; refit with a box that reaches 0 mm, or bound the springs |
| Wing model equations (rustyAC reading, pitch added to the angle, height multiplier at the wing point) | not testable from files | AC steady circles at 100 and 200 km/h |
| Footprint 4.58 × 2.0 m (wheels ± 0.5 m) vs sf70h_f1 5.01 × 2.07 | on-track checks are more lenient than the sf70h_f1 runs | decide the AC footprint |
| Yaw inertia from the box formula: 1556 kg·m² (sf70h_f1 1160, PL14 560) | not swept | in-game yaw response test |
| ERS and DRS not modelled (replica has the MGU-K data, off) | | decision |
| Licensing: `data/F1MODELL` (121 Kunos data files) and `F1MODELL.zip` are tracked in this repo since `dd122ee`, and Jad's README says the generated numbers stay out of the public repository on purpose | the repo has a GitHub remote | Ibrahim to decide before any push |
| Jad's code lives only on `origin/ac-sf70h-car`, the worktree is a detached HEAD | | vendor `accar` into a tracked place |

## 8. How to reproduce

All from `/Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent`, one process at a time:

```
.venv/bin/python -I runs/ac_car_check/build_f1modell.py          # replica_f1modell.json
.venv/bin/python -I runs/ac_car_check/reproduce_jad.py           # F1MODELL contents -> Jad's replica.json exactly
.venv/bin/python -I runs/ac_car_check/names_consistency.py       # 40/40
.venv/bin/python -I runs/ac_car_check/verify_report.py           # 77 rows
.venv/bin/python -I runs/ac_car_check/diff_replicas.py           # the 13 aero parameters
.venv/bin/python -I runs/ac_car_check/aero_consistency.py        # shape ID vs names
.venv/bin/python -I runs/ac_car_check/load_drive.py
.venv/bin/python -I runs/ac_car_check/qss_compare.py             # 8 s
.venv/bin/python -I runs/ac_car_check/determinism.py             # run twice and diff
.venv/bin/python -I runs/ac_car_check/determinism_env.py
.venv/bin/python -I runs/ac_car_check/patch_safety.py
.venv/bin/python -I runs/ac_car_check/demo_laps.py ac path 0.06 0.03 20   # ac|jad|f1, path|iqp
.venv/bin/python -I runs/ac_car_check/demo_rate.py ac            # ac|jad|f1, about 4 min
.venv/bin/python -I runs/ac_car_check/knob_map.py
.venv/bin/python -I runs/ac_car_check/ggv_ride.py
.venv/bin/python -I runs/ac_car_check/turbo_ctrl_variant.py
.venv/bin/python -I runs/ac_car_check/sens_cg_brake.py
```

`_paths.py` puts `ocd_first_lap-ac` and `ac_sf70h_car` first on `sys.path` (`-I` ignores `PYTHONPATH`). Jad's `replica.json` is untouched; the corrected one is `runs/ac_car_check/replica_f1modell.json`.

Things I am unsure about:

- The `ctrl_turbo0.ini` reading (boost target, and its product with the gear factor) is my interpretation of a file Jad also left unused; the 531 kW figure is a bound on how wrong the power could be, not a measurement.
- The `-I` flag was used for all Python that reads F1MODELL; F1MODELL contains no `.py` files.
- QSS uses the steady-boost engine, so it is an optimistic limit. The scripted-driver laps and determinism runs use `turbo='ac'` (lagged).
- I used the same demo traction control for AC as for sf70h_f1; a retune for κ-peak 0.12 would probably help the AC car at f = 0.9, not tested.
- Open-loop braking distance and QSS braking depend on the brake-torque assumption (§7).
