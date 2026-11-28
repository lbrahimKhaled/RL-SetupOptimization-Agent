# AC SF70H: all 15 setup-agent knobs on the corrected replica

Status: PROPOSAL for approval, 27 Nov 2026. Architect (read-only). No repo code was edited. Every number marked [C] was measured here with
throwaway scripts in `/private/tmp/claude-501/-Users-ibrahimkhaled-Documents-RL-SetupOptimization-Agent/bc38a4cb-a10f-4c1a-b8c2-bc5e9a5b8b23/scratchpad/`
(`proto_r4.py` = prototype translator + per-knob QSS table, `t_keys.py`, `t_lsd.py`, `t_fitrules.py`, `t_fitvalid.py`, `t_roll.py`, `t_nums.py`; session-local, so the
coder reproduces them as tests, §4).
Labels: [F] formulation / Ibrahim's decisions, [C] code or data checked for this spec, [L] literature or research note, [J] architect judgement.
Inputs: `docs/handoff/AC_CAR_check.md` (§2.4, §6), `runs/ac_car_check/replica_f1modell.json`, Jad's `accar` (`ocdlap_glue.py`, `to_ocd.py`, `aero.py`) in
`ocd_first_lap-ac/ac_sf70h_car`, `/Users/ibrahimkhaled/Downloads/F1MODELL/{setup,suspensions,drivetrain,car,brakes,tyres}.ini`, `ocd_lap/{car_setup,translator,aero_map,backend,cars}.py`,
`docs/research/AC_brake_torque.md`, A3 (`RL-SetupOptimization-Agent-a2/docs/specs/A3_single_track_final.md`, `rlsetup/critic/knobs.py`, `rlsetup/a2/setup_map.py`,
`rlsetup/critic/sources/f1_game_map.py`).
Hard rules kept: `ocd_first_lap` and its worktrees untouched; Jad's code wrapped (dynamic subclass, function calls), never edited. The AC car needs the `-f1`/`-ac`
`ocd_lap` (its `CarSpec` has `steer_max_rad`, `brake_torque_Nm`, `setup_cls`; the venv's default `ocd_first_lap` checkout lacks them, checked) [C].

## 0. The design in one screen

| # | Decision | Why |
|---|---|---|
| D1 | The 15 knobs live on the **AC typeable box**: bounds are `setup.ini` MIN/MAX (narrowed only where stated), stored in AC units and AC steps. Physical quantities (K_phi, chi, rake, CzA, aero share, total toe) are derived and logged, not acted on. | Ibrahim: a chosen setup must be typeable into AC. Where AC has one parameter per axle (bars, wings, ride heights) the AC axes form a rectangle; the thesis pairs (K_phi, chi), (level, share), (height, rake) do not (§2.2, O1). |
| D2 | All 15 reach OCD through **one pure function** `ac_overrides(ac_setup) -> 40 owned OCD keys`; the other 181 replica keys stay fixed. The merged dict is set as `backend.overrides` **per reset** and wins over `translate()` (OCD applies `overrides` after `translate`). | Measured: `translate()` writes 76 keys; 72 are already in the replica, the other 4 are the toe keys. With the owned keys supplied, zero placeholder values leak (§2.1). |
| D3 | `ACSetup` is **not** a `Setup` subclass. It has no `final_drive_ratio`, `aero_level`, ... A stock `ocd_lap` or QSS path handed an `ACSetup` raises `AttributeError`. A private shim `Setup` carries only brake bias and final drive 1.0 into `OCDBackend.reset`. | Fail loud: the silent alternatives are TUM's 575 kW engine in `qss_lap.machine_limit` and the placeholder aero map. |
| D4 | **Snap to the AC grid before evaluation** (default on, O3). Labels, caches and critic inputs use the snapped setup. | Typeable = evaluated. Also needed for bit-identity: the Hz to N/m round trip is not exact (rear 30 kN/m comes back as 29999.999999999996) [C]. |
| D5 | Aero: the wing angles (0-30 deg, front pair tied) go through Jad's `AcAero.fit_ocd` at the setup's wings and static ride heights, with a **new fit rule R4** (cubic, front box from the ground, box travels with the static heights). The replica's aero keys are regenerated as `replica_f1modell_v2.json`. | The replica's box overshoots AC's own wing model at 90 m/s by +21 % for the default setup, +72 % at the lowest front height and +85 % with both wings at 30; R4 puts 30 of 32 checked points within 3 % (§2.4). |
| D6 | LSD locks: **OCD-only knobs, "not settable in AC"**, bounds [0, 1] unchanged, defaults 0.15 / 0.30 (O2). Coast lock is dead in OCD (verified). | `setup.ini` has no differential item; `drivetrain.ini` POWER/COAST are car data. |
| D7 | Brake torque stays a **parameter** (`brake_torque_total_Nm`, default 15 600, OPEN §11.6, O5). Not a knob, not in the translator. | Researched separately: 55 % x2 (7.8 kN m), 30 % x4 (15.6 kN m), 15 % x1 (`docs/research/AC_brake_torque.md`). |
| D8 | Calibration constants (rod to height ratio, toe unit and arm, camber zero point, wing unit) are named parameters of the car config with a provisional value and a status. They change the physics, never the [-1, 1] box (the box is defined in AC units). | Several are inferred from file defaults only (§2.7). |

## 1. Evidence checked

| check | result | label |
|---|---|---|
| Which OCD keys does `translate()` write that the replica does not cover? | **Only** `suspension.toe_out_rad.{front,rear}_{left,right}` (4 of 76). 72 overlap the 217 replica keys; the other 145 replica keys are never touched by `translate()`. Warnings from `translate` on the default AC setup: none. | [C] `t_keys.py` |
| Ownership split of the 217 replica keys | 36 knob-owned (2 springs, 2 bars, 2 packer gaps, 2 static ride heights, `cog.height_m`, 21 aero = 20 coefficients + `c_d`, 4 camber, 2 locks) + 181 fixed. With the 4 toe keys: 40 owned. | [C] |
| Jad's glue today | Only brake bias and the two toes move anything (AC_CAR_check §6): `OCDBackend.reset` applies `translate()`, then `params.update(self.overrides)`; `build()` passes `overrides=replica['ocd']`. | [C] `backend.py` reset L133-149, `ocdlap_glue.py` L43 |
| Default re-creation | Prototype translator at the AC defaults, toe keys removed (as in the replica): QSS lap 85.409 s = AC_CAR_check's 85.41 s. 35 of 36 owned non-aero keys equal the replica bit for bit; `packer.gap_m.rear` differs by 1e-17 (0.037784950152499996 vs 0.0377849501525) through float order, so Jad's expression has to be copied verbatim. | [C] `t_default_check.py` |
| Hz round trip | front 40 and 80 kN/m exact; rear 15, 30, 50 kN/m come back 1 ulp off. | [C] `t_nums.py` |
| Units from "file default lies inside the setup range" | springs kN/m (40 in 40-80, 30 in 15-50), bars N/m (64000 in 30000-100000, 15000 in 5000-30000), packers mm, wings deg (14 / 16 in 0-30), bias % (54 in 52-68). `ROD_LENGTH` unit **0.1 mm** (front 0.025 m = 250 in 100-500, rear 0 in -300..400; the only power of ten that puts the front default in range). Toe: front 0.0005 m is 50 in 0-100 for a 0.01 mm unit, 5 for 0.1 mm; 0.1 mm would allow 10 mm of rod shift (about 7 deg), so 0.01 mm is the only physical reading. | [C] files, [J] reading |
| Camber default | `STATIC_CAMBER` -3.0 / -2.0 deg lies inside the setup ranges (-3.6..+1, -2.5..0); Jad read about 0 / -0.5 deg in the game and put 0 in the replica. These do not agree. | [C] |
| Per-knob QSS effect (Catalunya safe line, corrected replica + R4 aero, one knob moved to each AC end, prototype translator, default 85.514 s) | front wing 0: **+5.03**, 30: -0.37; rear wing 0: +0.70, 30: +1.09; front height 30 mm: -0.40, 70 mm: +0.70; rear height 60 mm: -0.50, 130 mm: +0.67; front camber -3.6: **-0.68**; rear camber -2.5: -0.01; front bar 30k / 100k: -0.29 / +0.17; rear bar 5k / 30k: +0.27 / -0.27; rear spring 15k / 50k: +0.20 / -0.20; front spring 80k: +0.12; brake bias 0.52 / 0.68: +0.08 / +0.26; rear toe -120 / +120 units: +0.23 / -0.16; front toe 0: +0.03; drive lock 0 / 1: +0.00 / +0.27; **coast lock 0 / 1: 0.000 / 0.000**. | [C] `proto_r4.py` |
| QSS resolution | Changing the aero fit box flips the sign of the default-toe effect (+0.048 s with the replica box, -0.044 s with R4): differences below about 0.05 s are g-g-v measurement jitter, not signal. | [C] `t_default_check.py` |
| Coast lock | Bit-identical yaw rate, vy, vx and rear slips in three open-loop manoeuvres (coast, power 0.7, brake 0.2) for lock_coast 0, 0.3, 1; drive lock moves the yaw rate by 0.3 % at power 0.7. Matches "coast lock no effect" (PROJECT_CONTEXT §7). | [C] `t_lsd.py` |
| Dynamic ride height (OCD hold, front / rear mm) at 60 / 90 m/s | default 25.3 / 73.0 and -0.8 / 52.3; front rod 100: 10.1 and **-10.5**; front rod 500: 52.1 and +29.4; rear rod -300: rear 42.0 and 24.0. OCD has no floor; AC's `height_frontwing_CL.lut` starts `0|0, 0.010|1.14` (lift multiplier 0 at h = 0). | [C] `t_hold.py`, F1MODELL |
| Aero polynomial vs AC's own wing model at the ride heights actually visited (30/60/75/90 m/s holds; 8 setups) | replica rule (quadratic, box 25-65 / 55-110 mm at the default, shifted with the static heights): +0.1 % at 60 m/s, **+21 % at 90 m/s** default, +72 % (front rod 100), +85 % (wings 30/30). R4 (cubic, front box [0, h_f+5 mm], rear box [h_r-50, h_r+5 mm]): 30 of 32 points within 3 %; the two outside are 90 m/s with front ride height -5.5 mm (+11.7 %) and rear rod 400 (-5.6 %). The reference is AC's model at the 200 km/h controller state, so AC's own speed fade above about 245 km/h is a separate, known gap. | [C] `t_fitvalid.py`, `t_fitrules.py` |
| Effect of the fit rule on Barcelona QSS knob deltas | Replica box vs R4: wings and ride-height deltas differ by <= 0.07 s (front wing 30: -0.365 vs -0.369; three aero knobs together -1.156 vs -1.215). Default lap +0.06 s (85.457 -> 85.514, same toe) or +0.15 s without toe (85.409 -> 85.558). Barcelona QSS v_max 94 m/s but few corners above 75 m/s; Monza, the next test track, is more exposed and not measured. | [C] `t_r0r4.py` |
| Roll box under AC bar ranges | If the roll knobs stay (K_phi, chi): only **24 %** of the AC hull box (K_phi 1.68e5-5.18e5, chi 0.51-0.93) has both bars inside AC's ranges; 4 % for the sf70h_f1 box. AC-native bar axes: 100 %. (sf70h_f1's own K_b >= 0 gate leaves 52 % of its box.) | [C] `t_roll.py` |
| AC tyre camber parameters | `tyres.ini` `CAMBER_GAIN` 0.213 / 0.260, `DCAMBER_0` 1.4, `DCAMBER_1` -13 are not in the replica; OCD keeps the AV-21 camber terms (PDY3 0.1, PVY3 -0.97, PVY4 -0.41, PKY3 -0.6). `ocd_first_lap/docs/stage6/ac_model.md`: "different parameterisation; not mapped". With AC's stated grip law, -3.6 deg is about +3.8 % peak grip (my arithmetic). What OCD does at -3.6 deg is the -0.68 s above. | [C] files, [J] arithmetic |

## 2. Design

### 2.1 How a knob reaches OCD, order of application, key ownership [C]
Order inside one `backend.reset(setup, pose)` (OCD code, unchanged):
1. `base_params` = shipped OCD JSON <- `spec.ocd` <- constructor `overrides` (built once).
2. `translate(shim_setup, params)` writes its 76 keys (placeholder aero, bars, springs, dampers, camber, toe, LSD, packers).
3. `params.update(self.overrides)`: **this is where AC wins.**
4. Initial-state keys; `brake_bias_front` is read from the shim.

The AC wrapper (a dynamic subclass of the class that `accar.ocdlap_glue.build()` returns; Jad's file untouched) therefore does, per reset:
```
owned, warnings = ac_overrides(ac_setup, cfg)            # pure, cached by snapped-setup digest
self.overrides = {**cfg.fixed_ocd, **owned}              # fixed = replica keys minus the 36 owned
saved = bk.Powertrain
try:     state = super().reset(shim_setup(ac_setup), pose)
finally: bk.Powertrain = saved                            # hardening, AC_CAR_check 2.3
self.warnings = warnings                                  # replaces the placeholder-aero and lift warnings
```
Constructor `overrides` = `fixed_ocd` only. `spec.ocd` = fixed + the default owned values, so code that reads geometry from the spec sees a sane car. `ac_overrides`
must cover every key `translate()` writes that is not in `fixed_ocd`; a static test enforces it (T4), so a future new key in `ocd_lap`'s translator cannot leak.

Ownership (40 keys; prefix `vehicle_dynamics_double_track.` omitted):

| knob(s) | owned OCD keys |
|---|---|
| 0, 1 ride freq | `suspension.vehicle_spring_stiffness_Npm.{front,rear}`; derived `suspension.packer.gap_m.{front,rear}` |
| 2, 3 bars | `suspension.antirollbar_virtual_spring_stiffness_Npm.{front,rear}` |
| 4, 5 heights | `aerodynamics.static_ride_height_{front,rear}_m`, `cog.height_m`; and the aero fit box |
| 6, 7 wings | `aerodynamics.{c0,c1_F,c1_R,c2_F,c2_R,c3_F,c3_R,c4,c5,c6,a0,a1_F,a1_R,a2_F,a2_R,a3_F,a3_R,a4,a5,a6,c_d}` (21) |
| 8 bias | none: shim `brake_bias_front` (used by OCD's `wheel_brake_torques`) |
| 9, 10 camber | `suspension.camber_out_rad.{front,rear}_{left,right}` |
| 11, 12 toe | `suspension.toe_out_rad.{front,rear}_{left,right}` (new; the replica never set them) |
| 13, 14 locks | `drivetrain.LSD_lock_drive`, `drivetrain.LSD_lock_coast` |

Fixed (not knobs, AC data): four-way dampers and knee speeds, heave springs and dampers (x2 conversion kept), packer stiffness, `LSD_preload` 150, `A_m2`, `l`, `l_f`,
`vehicle_damper_coefficient`, mass, inertias, tyres, roll centre, air density, final drive 1.0.
Consequence: AC dampers are absolute N s/m, so changing a spring does **not** rescale the damping (sf70h_f1's translator holds zeta fixed instead). That is what typing the setup into AC does. [J]

Derived-key rules:
- Packer gap = `PACKER_RANGE` - sprung_corner g / (K_w + K_heave), Jad's expression verbatim (`to_ocd.py` L320-323); ranges 0.040 front, 0.050 rear, heave 120 kN/m.
- CoG height = replica value + ((h_f - 0.045)(l - l_f) + (h_r - 0.090) l_f) / l (ocd_lap's own rule in `aero_map.py`, with AC's reference heights 45 / 90 mm).
- `static_ride_height_*_m = -h` (OCD's sign convention).

### 2.2 The 15 knobs: AC mapping and bounds
Slot order of the sf70h_f1 knob list is kept (A3 code indexes by slot). Names in **bold** differ from the sf70h_f1 knob (O1).
Corner sprung mass for Hz: 155.35 kg front, 186.77 kg rear (`CarGeometry.from_params`, fuel 55 L); tracks 1.66 / 1.55 m.

| # | knob (unit) | AC item, range, step | knob bounds | AC default (normalised) | AC unit -> OCD |
|---|---|---|---|---|---|
| 0 | `ride_freq_front_hz` (Hz) | `SPRING_RATE_LF/RF` 40-80 kN/m, step 10 (5 levels) | [2.554, 3.612] | 2.554 (-1.00) | K_w = m_f (2 pi f)^2, snapped to the 10 kN/m grid; AC "wheel rate" = OCD wheel rate (no motion ratio) |
| 1 | `ride_freq_rear_hz` | `SPRING_RATE_LR/RR` 15-50 kN/m, step 5 (8 levels) | [1.426, 2.604] | 2.017 (+0.00) | same with m_r |
| 2 | **`arb_front_Npm`** (N/m) | `ARB_FRONT` 30000-100000, step 2000 (36 levels) | [30 000, 100 000] | 64 000 (-0.03) | c_ar = 2 k (Jad: AC's bar acts on each hub with k, OCD with c/2 on the pair); bar roll rate K_b = k t^2 = 82.7-275.6 kN m/rad |
| 3 | **`arb_rear_Npm`** | `ARB_REAR` 5000-30000, step 2000 (13 levels, last on grid 29000) | [5 000, 29 000] | 15 000 (-0.17) | same; K_b = 12.0-69.7 kN m/rad |
| 4 | `ride_height_front_m` (m) | `ROD_LENGTH_LF/RF` 100-500, step 10 (unit 0.1 mm) | [0.030, 0.070] at rho_f = 1 | 0.045 (-0.25) | h_f = 0.045 + rho_f (rod - 250) 1e-4; rho_f = rod to height ratio, **provisional 1.0** |
| 5 | **`ride_height_rear_m`** (replaces `rake_m`) | `ROD_LENGTH_LR/RR` -300..400, step 50 (15 levels) | [0.060, 0.130] at rho_r = 1 | 0.090 (-0.14) | h_r = 0.090 + rho_r rod 1e-4; rake = h_r - h_f is derived |
| 6 | **`front_wing_deg`** (replaces `aero_level`) | `WING_1` = `WING_2` 0-30, step 1 | [0, 30] | 14 (-0.07) | angle = setup value (default `ANGLE` 14 lies in 0-30; assumed) |
| 7 | **`rear_wing_deg`** (replaces `aero_front_share`) | `WING_3` 0-30, step 1 | [0, 30] | 16 (+0.07) | same |
| 8 | `brake_bias_front` | `FRONT_BIAS` 52-68 %, step 1 | [0.52, 0.68] | 0.54 (-0.75) | value / 100 on the shim |
| 9 | `camber_front_deg` | `CAMBER_LF/RF` -3.6..+1, `STEP=1` in the ini (see notes) | [-3.6, 0.0] | **0.0, placeholder** (+1.00) | direct, deg to rad, negative = top inward |
| 10 | `camber_rear_deg` | `CAMBER_LR/RR` -2.5..0 | [-2.5, 0.0] | 0.0, placeholder (+1.00) | direct |
| 11 | `toe_front_deg` | `TOE_OUT_LF/RF` 0-100 (toe-in impossible), unit 0.01 mm of steering-arm shift | [0.0, 0.703] | 0.352 (0.00) | atan(u 1e-5 / 0.0815 m) per wheel, positive = toe-out |
| 12 | `toe_rear_deg` | `TOE_OUT_LR/RR` -120..120 | [-0.582, 0.582] | 0.029 (+0.05) | atan(u 1e-5 / 0.1181 m) per wheel |
| 13 | `lsd_lock_drive` | none (`drivetrain.ini` POWER 0.15) | [0, 1] | 0.15 (-0.70) | direct |
| 14 | `lsd_lock_coast` | none (`drivetrain.ini` COAST 0.30) | [0, 1] | 0.30 (-0.40) | direct; no effect in OCD |

Notes per knob [J unless marked]:
- **Springs.** Hz is kept as the knob unit (thesis K_w = m (2 pi f)^2); the bounds are the AC range converted. They are far from sf70h_f1's [2.5, 8] Hz, so the same normalised value means a different car. Only the corner spring is the knob; the fixed 120 kN/m heave spring does not stiffen roll. The front default sits on the lower bound.
- **Bars.** AC-native axes (O1): K_b >= 0 by construction, no repair. `K_phi = K_b,f + K_b,r + 0.5 K_w,f t_f^2 + 0.5 K_w,r t_r^2` and `chi = front share` are logged for every setup, so the thesis quantities stay available.
- **Ride heights.** The bounds are fixed in rod units; metres follow rho. rho is unverified (one in-game point per axle: 45 / 90 mm at rods 25 / 0 mm). A new rho moves the physics, not the box. The lower end of the front box is where OCD's dynamic front height at 90 m/s goes negative (§2.4, O4).
- **Wings.** Front wings tied (left = right by decision); diffuser and monkey-seat wings stay at their file angles. The front wing is the dominant knob (0 deg costs +5 s) and its optimum is the upper bound 30 (-0.37 s): expect picks at the bound, a real AC property.
- **Brake bias.** Direct. `BRAKE_POWER_MULT` (80-100 %) is fixed at 100 %; it scales the D7 torque parameter, it is not a knob.
- **Camber.** Two reasons to doubt the effect size: (i) the zero point (replica 0 deg, file default -3.0 / -2.0 deg, in-game reading about 0); (ii) the magnitude: OCD's camber thrust is the AV-21 coefficient set, not AC's `CAMBER_GAIN` law. Front camber is the largest non-aero effect found (-0.68 s) and an optimiser will sit on -3.6. AC's range above 0 is cut (no racing use, outside what the model was looked at): a deliberate narrowing inside the typeable box. The ini says `STEP=1` with `MIN=-3.6`, which is not a usable grid: **no snapping for camber** until the game's slider step is read (§2.7).
- **Toe.** Unit and arm length are my reading (arm = |WBTYRE_STEER.z - mid(WBTYRE_TOP.z, WBTYRE_BOTTOM.z)| in `suspensions.ini`). Effects are small (<= 0.23 s); ranges are narrower than sf70h_f1's +-0.5 deg and front toe-in is not reachable in AC.
- **Locks.** §2.5.

If Ibrahim keeps the thesis pairs (O1 option B), the same translator sits behind a front end that derives the AC-native values from (K_phi, chi), (level, share), (height, rake) and marks a point infeasible when it falls outside AC's ranges (24 % feasible for the roll pair [C]).

### 2.3 Snapping [J, O3]
`ACSetup.snapped()` rounds every knob to its AC grid (springs, bars, rods, wings, bias, toe in units; camber and locks continuous), computed from AC units so grid values are exact floats (40000.0, 30000.0, 128000.0 for 2k, ...).
- The evaluated setup, the (setup, seed) cache key, the stored `p` and the critic input are the **snapped** values; the proposal before snapping is logged beside them.
- Optimisers and the actor propose continuous values inside the box. Plateaus are the price (the front spring has 5 levels); free cache hits and exact reproducibility are the gain.
- Export to AC is a table of UI values with units (`to_ac_ui()`). No `.ini` writer until the saved-file indexing is verified (`ocd_first_lap-ac/docs/setup_coverage.md`: the saved `VALUE` entries do not establish units or indexing).

### 2.4 Aero translation and the fit rule R4 [C]
- `ac_overrides` evaluates `AcAero.fit_ocd(v_kmh=200, rh_f, rh_r, order)` with the wing angles set to the knob values and **restored in `finally`** (the model is mutable state; test: the same (fw, rw) gives the same coefficients whatever was fitted before). One fit costs 11 ms; cache by (fw, rw, h_f, h_r) in process, optionally on disk keyed by the hash of the F1MODELL aero files.
- **R4:** order 3 (OCD has `c3_F`, `a3_F`, `c5`, `c6`, ...), front box `[0, h_f + 5 mm]`, rear box `[max(0, h_r - 50 mm), h_r + 5 mm]`. Reason: the visited ride heights run from the static value down to the floor at speed, and the replica's front box (25-65 mm) starts above where the car drives at 60-90 m/s. Error numbers are in §1.
- The default replica must use R4 too, otherwise the default setup is not the default of the knob space: `replica_f1modell_v2.json` = replica with the 21 aero keys regenerated by `ac_overrides(default)` through the same code path. Default QSS lap moves +0.06 s with toe, +0.15 s without (§1; jitter about 0.05 s).
- **Ground-contact gate (O4).** A setup is recorded as infeasible and not driven if, in the 90 m/s hold (track v_max) used by `scripts/bcn_setup_sweep.py`, the dynamic front or rear ride height is below 0 mm. The AC default passes (+2.1 mm front at 90 m/s with R4); front rod 100 (-5.5 mm) does not. Plus `ac_lift_warnings`: polynomial lift outside OCD's [0, 5] clamp at the static or the lowest dynamic height. A3's policy for sf70h_f1 was "keep the bounds and report"; here a gate is recommended because AC's real car cannot go below the floor and the polynomial is wrong exactly there.
- Known and untouched: AC's own aero fades above about 245 km/h (OCD's coefficients are constants, fitted at 200 km/h); progressive springs and packers are not modelled (AC_CAR_check §7).

### 2.5 The two LSD knobs [J, O2]
Facts: `setup.ini` has no differential item; `drivetrain.ini` `[DIFFERENTIAL]` POWER 0.15, COAST 0.30, PRELOAD 150 are car data; `ctrl_single_lock.ini` exists and nothing references it [C]. In OCD the drive lock matters a little (+0.27 s QSS at 1.0, 0.00 s at 0), the coast lock not at all.
- **(c1) OCD-only knobs, flagged "not settable in AC" (recommended).** Same bounds as sf70h_f1, so the normalisation of slots 13-14 is unchanged. Every report of a chosen setup states the two values and "not typeable". The AC confirmation runs with the car's own 0.15 / 0.30. Pre-registered diagnostic per final pick: |label(chosen locks) - label(0.15 / 0.30)|, free in OCD. Cost: two search dimensions that are mostly noise (coast: exactly none).
- (c2) Map to `drivetrain.ini` POWER/COAST by editing the car data on the confirmation PC. Settable for experiments, but not setup items: I would not call that "typed into AC".
- (c3) Replace the two slots by AC-settable knobs with real effect (dampers were in the 16-knob list). This changes the 15 (PROJECT_CONTEXT §11.1, A3 Q7) and contradicts "all of our 15 knobs": Ibrahim's call.
Recommendation (c1) now; report the coast knob as dead.

### 2.6 AC setup items the 15 do not cover [C]
All fixed at the replica value (= AC default) with their existing conversions: corner dampers (bump, fast bump, rebound, fast rebound, per axle, L = R) and heave dampers HF/HR (x2); heave springs HF 80-180 / HR 70-150 kN/m (default 120, x2 on K_h); bump-stop rate 150-250 and packer range 20-80 / 40-150 mm; tyre pressures 6-28 psi (no pressure model in OCD, dropped by Ibrahim); fuel 5-133 L (mass fixed at 55 L = 769.25 kg); brake power 80-100 % (fixed 100 %); left/right and the two front wings separately (tied). Not in `setup.ini` and fixed: differential, gears and final drive (`USE_GEARSET=0`), ERS strategy, engine-brake map. Dampers, heave and packers do act in OCD (four-way damper and packer patches are on) and are the natural next knobs if the 15 are ever widened.

### 2.7 Calibration constants and what each needs
`AcCarConfig` holds them with value, source, status and a version string that enters every cache key.

| constant | provisional | status | how to settle |
|---|---|---|---|
| rho_f, rho_r (rod to ride height) | 1.0 | inferred | read ride height in the game at two rod values per axle (telemetry `rideHeight`) |
| camber zero point per axle | OCD camber = setup value | unverified | read the camber shown at the default setup and in telemetry (`camberRAD`); decides whether the replica default 0 is right |
| camber magnitude (CAMBER_GAIN, DCAMBER) | AV-21 OCD terms | not mapped | map AC's law to PDY3 / PVY3 / PVY4 / PKY3 (W1), or report camber as qualitative |
| toe unit and arm | 1e-5 m; 0.0815 / 0.1181 m | inferred | toe from the setup screen or wheel-heading telemetry at two values |
| wing value = angle | assumed | inferred | one aero circle test (AC_CAR_check §7) |
| UI step grids (camber, toe, rods) | camber none; others per ini | camber ambiguous | move each slider once in the game |

## 3. Repo changes (the 7 of AC_CAR_check §2.4 plus the translator)
Code location: the driving code is on this branch; A3's critic and A2 code is on `a2-pilot` and the S6 consolidation. Put everything AC in a new package `rlsetup/ac/` with no import of `rlsetup.critic`, so the consolidation merge stays trivial.

1. **Car registry.** `rlsetup/ac/__init__.py: register()` builds the `CarSpec` from `replica_f1modell_v2.json` (spec.ocd = fixed + default owned; `qss_speeds` 15..90; `qss_dyn_model_exp` 2.0; `steer_max_rad` 0.314; `brake_torque_Nm` = D7; `setup_cls = ACSetup`) and adds it to `ocd_lap.cars.CARS['ac_sf70h']`. Idempotent; called at import of `rlsetup.driving`, so forkserver and spawn workers, demo and eval processes have it. `cars.default_setup('ac_sf70h')` then returns an `ACSetup`, not the placeholder `Setup()`.
2. **Backend factory.** `rlsetup/driving/backends.py: make_backend(cfg)` returns the stock `OCDBackend` for every non-AC car (identical arguments to today, T7) and `AcSetupBackend` for AC cars; `DrivingEnv.__init__` calls it instead of constructing `OCDBackend`. `EnvConfig.max_brake_torque_Nm` for AC cars defaults to D7 (the env passes 12 000 explicitly today and overrides the spec).
3. **QSS.** `rlsetup/ac/qss.py` (port of `ac_common.qss_line`, about 20 lines, public pieces only): g-g-v with `overrides=ac_overrides(...)`, engine limit from `accar.powertrain.full_throttle_axle_force`, `speeds` 15..90, exponent 2.0. `qss_profile.compute`, `line_lap_time`, `corners.py:111` and `scripts/sha_line_setup.py` dispatch to it for AC cars and stay untouched for the others. The steady-boost engine limit is optimistic (AC_CAR_check §4).
4. **Setups.** `setups.get('ac_default')` returns `ACSetup()`; `CAR_SETUPS` untouched; `for_car` is not used for AC.
5. **Cache keys and provenance.** `qss_profile.cache_key`, the demo key, the corner-table key and every (setup, seed) label key add: sha256 of `replica_f1modell_v2.json`, sha256 of the F1MODELL files used (aero, `.ini`), the pinned `accar` commit (b51f7b4), a hash of `rlsetup/ac/*.py`, and the §2.7 constants.
6. **Config defaults.** D7 brake torque (15 600 default); demo traction control 0.06 / 0.03 kept (conservative for the 0.12 slip peak); `DemoConfig.brake_cap` as a per-car preset (0.3 of full torque is 4.7 kN m here); turbo `'ac'` stays the config default (`'ac'` / `'steady'` / `'linear'` is a driving-stage decision, AC_CAR_check §7).
7. **Importability.** `accar` stays outside this repo, reachable by a `.pth` in the venv (forkserver and spawn safe) and verified by commit hash in `register()`. Vendoring a copy would put Jad's unpublished numbers and the Kunos data into a repo with a GitHub remote (O6).
8. **Translator and knob space (new).** `rlsetup/ac/knobs.py`: `ACSetup` (15 AC-unit fields, `KNOBS`, `to_normalized`, `from_normalized(p, snap=True)`, `snapped`, `to_dict`, `replace`, `to_ac_ui`, `derived()` for K_phi / chi / rake / CzA / share). `rlsetup/ac/translate.py`: `ac_overrides`, `shim_setup`, `ac_warnings`. `rlsetup/ac/aero.py` (R4, cache). `rlsetup/ac/car.py` (config, hashes, `AcSetupBackend`, hardened patch).
9. **Knob-space parametrisation (A3 side, on the consolidated branch).** `rlsetup/critic/knobs.py` uses the global `KNOB`, `KNOB_ORDER` and one `CarConfig` (m_c 151.15 / 185.35 kg, t 1.6 m). Add a `KnobSpace` per car (order, bounds, normalise, denormalise, feasibility, setup from p) whose `sf70h_f1` instance returns exactly today's arrays, plus the AC instance from `rlsetup/ac/knobs.py`. `rlsetup/a2/setup_map.py: applied()` and `feasibility()` take the backend from `make_backend`. No existing artifact is rewritten.
10. **Replica v2 builder.** `scripts/ac_build_replica_v2.py` (calls Jad's functions only). Output hashed; `replica_f1modell.json` stays as the record of AC_CAR_check.

## 4. Tests
- **T1 default identity.** `ac_overrides(ACSetup())` merged over `fixed_ocd` equals the 217 replica-v2 keys bit for bit (packer gap included, with Jad's expression), plus the 4 toe keys at the default toe.
- **T2 knob reaches OCD, per knob.** For each of the 15 knobs at 25 %, 75 % and each bound of its box: run the real path (`make_backend`, `reset`), read `run_metadata()['parameters']` and `brake_bias_front`, and assert the changed key set equals the §2.1 table exactly (no more, no less), with values matching an independent computation. `lsd_lock_coast` changes exactly one key; bias changes only the wrapper value. This is the test that fails on today's glue for 12 of 15 knobs.
- **T3 fixed keys frozen.** For 200 seeded random setups the 181 fixed keys never change.
- **T4 no leak.** `set(translate(shim).keys()) <= set(fixed_ocd) | set(ac_overrides(...))` for the shim and 50 random setups, against the installed `ocd_lap`.
- **T5 purity and order.** Reset sequence A, B, A gives identical `params` for both A's; `ac_overrides` twice is equal; `bk.Powertrain` is the stock class after every reset (also in a process that then builds a stock `sf70h_f1` backend); the `AcAero` wing-angle state is restored.
- **T6 grid.** `snapped` is idempotent; grid values are exact floats; `to_ac_ui` values lie inside `setup.ini` MIN/MAX and satisfy `(v - MIN) % STEP == 0` for every knob except camber; the box is a subset of the parsed `setup.ini` ranges (parse the file every run).
- **T7 non-AC path untouched.** Hash of `params` and `brake_bias_front` from `make_backend` for `sf70h_f1` with `bcn_f1_best` and one A3 hold-out setup equals the hash recorded before the refactor; one A2 hold-out job is bit-identical (A3 S0 gate).
- **T8 processes.** In a `spawn` and a `forkserver` child `cars.get('ac_sf70h')` works and `make_backend` returns the AC backend; the 2-lap determinism hash (existing `determinism_env`) is identical in process and across processes for the default and one non-default setup.
- **T9 aero validity (sim).** For the 4 wing corners x 5 ride-height corners, holds at 30 / 60 / 75 / 90 m/s: |poly / AC wing model - 1| <= 3 % at 60 and 75 m/s, reported at 90; failing cases must coincide with the ground-contact gate or be listed.
- **T10 knob-effect regression (sim-runner).** The §1 QSS table is reproduced to +-0.05 s on Catalunya (the jitter level); a larger change means the translator changed.
- **T11 knob space.** `KnobSpace('sf70h_f1')` arrays equal the old `knob_bounds()` bit for bit; the AC space has 15 slots in §2.2 order.

## 5. Effect on existing A3 / critic artifacts (plan B) [C]
- **Valid only for `sf70h_f1`:** C3/C4 critics and bundles (bounds from the sf70h_f1 `KNOB`, `CarConfig` masses and track), the game q1 feature (click maps fitted to that box), the A1 encoder, actor and anchors, the R6b driver, A2/A3 labels and caches, S4/S5 results. Nothing here edits them; T7 and T11 protect them.
- **Not transferable to AC:** the p vector (slots 2-3 and 5-7 change meaning; slots 0-1 change range, and the sf70h_f1 rear box [2.5, 8] Hz meets AC's [1.43, 2.60] only above 2.5 Hz). The game critic's inputs are in the sf70h_f1 box; a bridge from AC values would clip most rear springs. Recommend: for the first AC setup runs drop the q1 feature (QSS head plus driven residual only, QSS batch rebuilt on AC, free) and use the AC default as the anchor.
- **K\*** (10k fine-tune steps) was chosen on R6b / sf70h_f1. The AC car needs its own driver (stage not done), has a 5 s front-wing range and a 340 km/h top speed; K\* and the 7-in-30 label rule need an S1-style re-measurement before any AC search.
- **Plan B:** if the AC knob path is not accepted or not ready, the thesis runs on sf70h_f1 as in A3 and AC stays a confirmation car. An AC export of an sf70h_f1 setup exists only for the part inside the AC box (rear frequency above 2.6 Hz, rear bar outside 5-29 kN/m, front height outside 30-70 mm, toe-in are not typeable).
- z_car for the AC car must come from replica v2 (CzA, front share, power with the turbo-law caveat, brake-torque parameter). Not part of this spec.

## 6. Risks to watch in training (with the metric that reveals each)
| risk | metric |
|---|---|
| ranking by aero-fit artefact (polynomial above AC's wing model near the floor; worse at Monza speeds) | share of proposals blocked by the ground-contact gate; T9 error at the picks' visited heights; polynomial vs AC CzA at the picks' 90 m/s ride heights |
| camber knob pinned at -3.6 for a model reason | share of final picks at the front-camber bound; ablation: pick with camber at default; QSS attribution (-0.68 s) vs driven gain |
| plateaus from snapping stall a local search | fraction of proposals whose snapped digest was already evaluated; CMA-ES step vs level spacing of the 5-level front spring |
| front wing at the 30 bound | share of picks at 30 (expected, real); check the rear wing moves to the interior |
| dead and near-dead knobs inflate the dimension | per-knob sensitivity from the critic: coast lock, front toe, rear camber should read about 0; report them (they cost budget, not bias) |
| chosen locks not typeable | per final pick, |label(chosen locks) - label(0.15 / 0.30)| |
| calibration constants wrong (rho, toe unit, camber zero) | re-evaluate the final picks at rho in {0.5, 1, 2}, toe unit x10, camber offset +-2 deg; a changed pick order is a red flag, a common shift is not |
| fine-tune too short for far setups (front wing 0 is +5 s) | clean rate and label gain vs K for the farthest 10 % of setups |
| powertrain patch leaks into a stock backend | T5 in every mixed process; engine peak power logged per backend at reset |
| `ocd_lap` translator gains a key | T4 fails in CI |
| brake-torque reading wrong | AC_CAR_check §4 sensitivity (7.8 kN m: +0.3 s; 3.9 kN m: +5.4 s); rank of picks under the three readings |

## 7. Verdicts per layer
| layer | verdict |
|---|---|
| Jad's glue `ocdlap_glue.build` as the base | APPROVE-WITH-NOTES: wrap by dynamic subclass; set `overrides` per reset, not at construction; restore `bk.Powertrain` in `finally`; one AC env per process stays the rule until then. |
| Replica overrides (`replica_f1modell.json`) | **CHANGES-REQUIRED**: split into 181 fixed + 36 owned; add the 4 toe keys (default 0.35 / 0.03 deg; the replica had 0); regenerate aero with R4 as v2. |
| Knob translator for the AC car | **CHANGES-REQUIRED** (new): `ACSetup`, `ac_overrides`, shim, snapping, ground-contact gate, tests T1-T6. |
| 15-knob definitions on AC (slots 2-3, 5-7) | **Ibrahim decides** (O1); recommendation AC-native axes. |
| QSS plumbing and engine limit | **CHANGES-REQUIRED** (§3 item 3). |
| Car registry, backend factory, cache keys, importability | **CHANGES-REQUIRED** (§3 items 1, 2, 5, 7). |
| LSD pair | APPROVE-WITH-NOTES as OCD-only (O2). |
| Brake torque as a parameter | APPROVE (the value is O5 / §11.6). |
| A3 / critic artifacts | APPROVE-WITH-NOTES: valid for sf70h_f1 only; protected by T7, T11. |

## 8. Questions for Ibrahim (real decisions)
- **O1 (touches §11.1, A3 Q7).** Define slots 2-3 and 5-7 on the AC axes (two bars, rear ride height, two wing angles) as recommended, or keep the thesis pairs (K_phi, chi), (level, share), (height, rake) on a hull box with an AC feasibility filter (only 24 % of the roll box is typeable)? Derived thesis quantities are logged either way.
- **O2.** LSD pair: keep as OCD-only "not settable in AC" (recommended; coast lock is dead), freeze at 0.15 / 0.30 (13 live knobs), or replace by typeable dampers (changes the 15)?
- **O3.** Evaluate and store snapped (typeable) setups, as recommended, or continuous setups with snapping only at export?
- **O4.** Ground-contact gate on AC (recommended) or A3's "keep the bounds and report"? Related: front-height lower bound at the AC end (30 mm if rho = 1) or at the AC default?
- **O5 (§11.6).** Brake torque for the AC car: 15.6 kN m (Jad, per wheel x4), 7.8 kN m (CSP reading, x2, about 55 % in the research note) or 3.9 kN m. Parameter only; the knobs do not depend on it.
- **O6.** `accar` by `.pth` plus pinned commit (recommended) or vendored into this repo (licensing of Jad's numbers and the Kunos data on a repo with a remote)?

## 9. Needs web-researcher / in-game
- W1. AC's tyre camber law (`DCAMBER_0/1` grip factor, `CAMBER_GAIN` thrust as an added slip angle): the exact formula from the reimplementations cited in `ocd_first_lap/docs/stage6/ac_model.md` (rustyAC and the second one), to map it to MF5.2 PDY3, PVY3, PVY4, PKY3 for this tyre.
- W2. Units and semantics of `setup.ini` items in Kunos cars: `ROD_LENGTH_*` (0.1 mm?), `TOE_OUT_*` (0.01 mm of steering-arm shift?), wing `VALUE` (angle in degrees or an index added to `ANGLE`?), camber `STEP=1` with a fractional `MIN`, `SHOW_CLICKS` values.
- W3. Whether any Kunos F1 car exposes a differential in `setup.ini`, and what `ctrl_single_lock.ini` (unreferenced here) is for.
- In game (sim-runner, one session): camber default and displayed value, ride height at two rod values per axle, toe at two values, one aero circle test, slider steps for camber, toe and rods.

## Ibrahim's decisions (28 Nov)
- O1: knobs 2-3 and 5-7 on AC's own axes (front ARB, rear ARB, rear ride height, front wing, rear wing).
- O2: the two LSD-lock knobs are REPLACED by two damper knobs that AC's setup.ini exposes (still 15 knobs, all settable in AC). Architect/coder pick the two dampers with the largest QSS/driven effect and justify.
- O3: snap to the AC grid. Checked: the 15-knob AC grid has ~1e19 combinations (wings 31 steps, ARB 36/13, rods 41/15, toe 101/241, bias 17, dampers 25 each; coarsest: springs 5/8, camber 6/3), so the grid is not a limit.
- O4: reject setups with ground contact at speed (gate), not report-only.
- O5: brake torque stays a parameter; default x2 (per side, 7.8 kNm total) until an in-game brake test settles it.
- O6: accar via .pth + pinned commit (technical default).
- O2 revised (28 Nov, Ibrahim): the damper pair measured ≤0.004 s lap effect (docs/results/ac_dampers), so slots 13-14 become the HEAVE SPRINGS front/rear (SPRING_RATE_HF 80-180, SPRING_RATE_HR 70-150, N/mm, AC grid), settable in AC.
