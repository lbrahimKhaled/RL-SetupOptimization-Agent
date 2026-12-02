# AC SF70H setup.ini: units, camber law, differential items (W1, W2, W3)

Date of research: 2026-11-28. Questions from `docs/specs/AC_CAR_knobs.md` §9 (W1, W2, W3). Context: F1MODELL files in `/Users/ibrahimkhaled/Downloads/F1MODELL` (`setup.ini`, `suspensions.ini`, `aero.ini`, `tyres.ini`, `drivetrain.ini`, `ctrl_single_lock.ini` and the LUTs they name).

Convention: SAYS = quoted or reported from a source I opened. READING = my interpretation or arithmetic. Every WebFetch result passes through a summarising model, so quotes and code blocks below are what that tool returned, not a raw read; where it matters I cross-checked a second file or a numeric consequence. I could not run code in this session (no shell), so all arithmetic is by hand and marked.

## 0. Verdicts

| # | Question | Answer | Confidence | In-game check still needed |
|---|---|---|---|---|
| W2a | `ROD_LENGTH_*` unit | 1 unit = 0.1 mm = 1e-4 m of the spring's zero-point offset (not a link length). Hub-to-body ride height moves 1:1 with it (rho = 1.0) when both wheel rods change together | high (decompiled code + two stock files) | read `rideHeight` at two rods per axle; rho at the aero reference points is not 1 (see 2.6) |
| W2b | `TOE_OUT_*` unit | 1 unit = 1e-5 m = 0.01 mm of steering-rod body-end shift (outboard for positive, both sides). Angle = f(steering-arm geometry); about 0.0067 deg/unit front, 0.0042 deg/unit rear by my kingpin-axis calculation (spec: 0.0070 / 0.0049) | unit high; angle medium | toe at two values; **rear sign: a positive value is probably toe-IN on this car** (2.5) |
| W2c | `CAMBER_*` | item value is **tenths of a degree** (saved `VALUE=-30` = -3.0 deg); `MIN`/`MAX` in the ini are degrees (divided by 0.1 into spinner units); `STEP=1` is not 1 deg: plain mode rounds to whole spinner units, i.e. **0.1 deg grid**: front -36..+10 (47 levels), rear -25..0 (26 levels). It replaces `STATIC_CAMBER`, it is not added to it | high | displayed default and click size; Jad's "about 0 / -0.5 deg" is not explained by any source (2.4) |
| W2d | `WING_n` | angle in degrees, absolute (replaces the `aero.ini` `ANGLE` start value), multiplier 1.0. Then speed / gas controllers multiply it | high | one aero test, optional |
| W2e | `SPRING_RATE_*` | item unit N/mm; car value = 1000 x item (N/m). `SPRING_RATE_LF 40` = 40 N/mm = 40 000 N/m = `[FRONT] SPRING_RATE=40000` | high | none |
| W2f | `DAMP_*` | multiplier 1.0, N s/m, same as `suspensions.ini` | high | none |
| W2g | `SHOW_CLICKS` | per-item mode (with `[DISPLAY_METHOD] SHOW_CLICKS`): 0 plain value, 1 clicks = value/STEP, 2 clicks from MIN. **Saved `VALUE` is the spinner position**, so for mode 2 it is an index, for mode 0 the value in item units | high | none |
| W1 | Camber law | camber the tyre sees = `-asin(axle . road_normal)` of the hub matrix; hub matrix = fixed static-camber rotation x hub pose from five distance links; tyre: thrust `CAMBER_GAIN * sin(gamma)` added to slip angle, plus an asymmetric grip factor `1/(1 + 1.4 t + 13 t^2)` (`t = -|gamma|` when camber and effective slip share a sign, `+|gamma|` otherwise) | code high; hand estimate of camber gain medium-low | telemetry `camberRAD` at two static values |
| W3 | Differential in `setup.ini` | **F2004 and Lotus 98T: yes**, sections `DIFF_POWER`, `DIFF_COAST`, `DIFF_PRELOAD`. **SF70H, SF15-T, F138: no** (SF70H: none in F1MODELL `setup.ini`; saved setups of the other two carry none). SF70H's real diff is driven by `ctrl_single_lock.ini` (preload torque from gear and throttle) | exposure high; the controller explanation medium (the source flags it as inference) | optional: confirm the controller is active |

## 1. Sources and how far to trust them

- **No Kunos-published reference for setup.ini units exists that I could find.** Searches of docs.assetto.cn (the CSP community's "Assetto Corsa Dev Docs"), overtake.gg, assettocorsamods.net and gtplanet gave only forum remarks. The page https://docs.assetto.cn/en/car/physics/suspension (SAYS) "The page does not explain `SHOW_CLICKS` or `STEP`." (tool's summary of the page).
- **rustyAC** (https://github.com/thesupersupersigma/rustyAC, master `5879410036a43f851af7dec0ef33aababb8f9696` of 27 Nov 2026, GPL-3.0-or-later): a Rust port built from `acs.exe` 1.16. SAYS (README): "bit-exact", "test tools run the original `acs.exe` alongside the port and compare values"; "the author says much of the code was written with AI help". Self-reported accuracy. I used its **source** (`crates/rustyac-physics/src/car/setup.rs`, `.../car/suspension.rs`, `.../car/heave_spring.rs`, `.../tyre/sctm.rs`, `.../tyre/vanilla_tyre.rs`, `.../tyre/data.rs`) and its **docs** (`docs/map/suspension.md`, `aero.md`, `drivetrain.md`, `tyre*.md`, `docs/oracle/car_oracle.md`, `docs/oracle/tyre_oracle.md`). Source and docs are decompilation-based, so they agree on facts that came from the same binary; they are not independent of each other.
- **projectd-core** (https://github.com/ColleyLi/projectd-core, `develop` 08f5e364ad45f618b51935e302edb19fa5121918, 5 Sep 2021, fork, "initial commit" by wongfei): the page does not say it is derived from AC; the code's identifiers (`SCTM::solve`, `camberGain`, `dcamber0/1`) match rustyAC's PDB names. Used only as a second reading of the same tyre routine.
- **Kunos stock data** (unencrypted copies): `ks_mazda_mx5_cup_nd2` `setup.ini` and `suspensions.ini` via https://github.com/daniruiz/AC_MAZDA_MX5-ND2 (`ks_mazda_mx5_cup_nd2/data/`), read 2026-11-28. I used it as a grid test: the car's own defaults must sit on `MIN + STEP*n`.
- **Saved setups** (what the game writes): https://github.com/jankeesv/assetto-corsa-car-setups at commit `258894873835df5c0ce3044d3c5a3b5df6d43d22`: `ks_ferrari_sf70h/ks_red_bull_ring/1.06.ini`, `ks_ferrari_f2004/monza/Monza_2004.ini`, `ks_ferrari_sf15t/ks_red_bull_ring/Red Bull.ini`, `ks_ferrari_f138/ks_zandvoort/Zandvoort.ini`, `lotus_98t/imola/Qualify.ini`. User files, made with CSP (`[__EXT_PATCH]`), so they show which items exist and how `VALUE` is stored, not stock defaults.
- Local files: F1MODELL as listed above. Its `setup.ini` is consistent with the saved SF70H setup on dampers and heave springs (2.1), so I treat it as the same item set.

## 2. W2: what each setup item means

### 2.1 How the game reads a setup item (SAYS, `setup.rs`)

```rust
/// `multiplier`: the car's value is `multiplier * newValue`.
/// `labelMultiplier`: display factor of the setup screen.
add(format!("CAMBER_{wheel}"), StaticCamber(w), camber /* -/+0.0017453292 by side */, 0.1);
add(format!("TOE_OUT_{wheel}"), ToeOut(w), 0.00001, 1.0);
add(format!("ROD_LENGTH_{wheel}"), RodLength(w), 0.0001, 1.0);
add(format!("WING_{index}"), WingAngle(index), 1.0, 1.0);
add(format!("SPRING_RATE_{wheel}"), SpringRate(w), 1000.0, 1.0);   // unit "N/mm"
add(format!("DAMP_BUMP_{wheel}"), DamperBumpSlow(w), 1.0, 1.0);
add("DIFF_POWER".into(), DiffPowerRamp, 0.01, 1.0);                // unit "%"
add("DIFF_COAST".into(), DiffCoastRamp, 0.01, 1.0);
add("DIFF_PRELOAD".into(), DiffPreLoad, 1.0, 1.0);                 // unit "Nm"
```

Spinner (the setup screen's whole-number control; only items that have a section in `setup.ini` get one):

```rust
// mode: [DISPLAY_METHOD] + SHOW_CLICKS: 1 clicks, 2 clicks from the minimum, else plain
let min = (float("MIN") / label) as f64;   // label = labelMultiplier (0.1 for camber)
let max = (float("MAX") / label) as f64;
let step = setup.get_int(name, "STEP")...;      // read as an integer
let (low, high) = match mode { 1 => (cvtt(min/step), cvtt(max/step)),
                               2 => (0, cvtt((max-min)/step)),
                               _ => (cvtt(min), cvtt(max)) };
// position: mode 1 cvtt(value/step + 0.5); mode 2 cvtt((value-min)/step + 0.5); mode 0 cvtt(value)
// value(position): mode 1 step*position; mode 2 step*position + min; mode 0 position
```

READING:
- In **plain mode (SHOW_CLICKS=0)** the item is a whole number of item units and `STEP` is not used by this routine; the click size of the on-screen slider is not shown in `setup.rs` (probably `STEP`; check in game). `STEP` is read with `get_int`, so a fractional `STEP` in a modded file truncates.
- In **modes 1 and 2** the value sits on `STEP` (mode 2: `MIN + STEP*n`) and the position is rounded to nearest.
- **Saved `VALUE` = spinner position.** Test with the saved SF70H file (`ks_red_bull_ring/1.06.ini`) against F1MODELL `setup.ini` (mode 2 items): `DAMP_BUMP_LR VALUE=21` -> 1000 + 190 x 21 = 4990 = `[REAR] DAMP_BUMP=4990`; `DAMP_FAST_BUMP_LR 8` -> 500 + 120 x 8 = 1460 = `DAMP_FAST_BUMP`; `DAMP_FAST_REBOUND_LR 13` -> 2060 = file value; `DAMP_FAST_BUMP_LF 5` -> 1100 = file value; `DAMP_FAST_REBOUND_LF 8` -> 1460 = file value; `SPRING_RATE_HF 4` -> 80 + 10 x 4 = 120 kN/m = `[HEAVE_FRONT] SPRING_RATE=120000`; `SPRING_RATE_HR 5` -> 70 + 50 = 120 = `[HEAVE_REAR] SPRING_RATE=120000`. Seven exact hits, so mode-2 `VALUE` is an index and the unit chain is right. Mode-0 items store the value: `ROD_LENGTH_LF 130`, `PACKER_RANGE_LR 50`, `FRONT_BIAS 58`, `WING_1 17`, `CAMBER_LF -30`.
- This settles the indexing question left open in `ocd_first_lap-ac/docs/setup_coverage.md` ("the saved `VALUE` entries do not establish units or indexing"): a `.ini` writer needs the index for modes 1/2 and the value for mode 0.

### 2.2 Grid test on a Kunos stock car (independent of rustyAC)

Mazda MX-5 Cup ND2 `setup.ini` (via the tool; SHOW_CLICKS / MIN / MAX / STEP) against its `suspensions.ini` defaults:

| item | setup.ini | `suspensions.ini` default | on grid? |
|---|---|---|---|
| `ROD_LENGTH_LF` | 2 / 150 / 400 / 10 | `ROD_LENGTH=0.025` m | 250 (units of 1e-4 m) = 150 + 10 x 10 |
| `ROD_LENGTH_LR` | 2 / -200 / 100 / 10 | -0.010 m | -100 = -200 + 10 x 10 |
| `TOE_OUT_LR` | 2 / -170 / 0 / 5 | `TOE_OUT=-0.00070` m | -70 (units of 1e-5 m) = -170 + 5 x 20 |
| `SPRING_RATE_LF` | 0 / 37 / 58 / 7 | `SPRING_RATE=51000` | 51 = 37 + 2 x 7 |
| `SPRING_RATE_LR` | 0 / 62 / 107 / 15 | 77000 | 77 = 62 + 15 |
| `ARB_FRONT` | 2 / 25500 / 43500 / 4500 | `[ARB] FRONT=39000` | 39000 = 25500 + 3 x 4500 |
| `DAMP_BUMP_LF` | 2 / 4000 / 9500 / 500 | `DAMP_BUMP=6500` | 6500 = 4000 + 5 x 500 |
| `CAMBER_LF` | 0 / -3.8 / 0.8 / 1 | `STATIC_CAMBER=-3.1` | -3.1 is inside the range read as degrees; -31 tenths is not inside -3.8..0.8 read as tenths |

The same test on F1MODELL: front rod 250 = 100 + 10 x 15, rear 0 = -300 + 50 x 6, front spring 40 = MIN, rear spring 30 = 15 + 5 x 3, `ARB_FRONT 64000` = 30000 + 2000 x 17, `ARB_REAR 15000` = 5000 + 2000 x 5, `DAMP_REBOUND_LF 3850` = 1000 + 190 x 15, `PACKER_RANGE_LF 40` and `BUMP_STOP_RATE 200` inside their ranges. The unit of 1e-5 m for toe fits the Mazda rear (-70 on grid) and would not at 1e-4 m (-7 is not on `-170 + 5n`).

### 2.3 Items one by one

| item (F1MODELL) | item unit | car-side value | source |
|---|---|---|---|
| `SPRING_RATE_LF/RF/LR/RR`, `_HF/_HR` | N/mm | x1000 -> N/m (wheel rate at the hub, no motion ratio) | `setup.rs` ("N/mm", 1000.0); `suspension.rs`: `force = (travel * progressive_k + k) * travel` |
| `ARB_FRONT/REAR` | N/m | x1 (`ARB_FRONT_NMM` x1000 exists for other cars) | `docs/map/suspension.md` §6; Mazda grid |
| `DAMP_*` (corner and heave) | N s/m | x1 | `setup.rs`; `suspensions.ini`: "Damper wheel rate stifness in N sec/m in compression" |
| `BUMP_STOP_RATE_*` | kN/m | x1000 (F1MODELL 150..250 vs `BUMP_STOP_RATE=200000`) | `docs/map/suspension.md` §6 |
| `PACKER_RANGE_*` | mm | x0.001 (F1MODELL 20..80 vs 0.040 m) | `docs/map/suspension.md` §6; F2004 round trip `0.06 m -> 0.059000004` (truncation to a whole mm) |
| `ROD_LENGTH_*` | 0.1 mm | x1e-4 m | `setup.rs`; 2.6 |
| `TOE_OUT_*` | 0.01 mm | x1e-5 m of rod shift | `setup.rs`; 2.5 |
| `CAMBER_*` | 0.1 deg | x(-/+)0.0017453292 rad by side | `setup.rs`; 2.4 |
| `WING_n` | deg | x1.0 | `setup.rs`; `docs/map/aero.md`; 2.7 |
| `FRONT_BIAS`, `BRAKE_POWER_MULT` | % | not in the rustyAC docs I opened (brake items "outside this material") | F1MODELL ranges 52..68 and 80..100 contain `FRONT_SHARE=0.54` / 100 % |

### 2.4 CAMBER (the `STEP=1` over -3.6..1 question)

SAYS (code): the `CAMBER` item has `multiplier = -0.0017453292` (even wheels) / `+0.0017453292` (odd) and `label_multiplier = 0.1`. 0.0017453292 rad = 0.1 deg. `MIN` and `MAX` are divided by the label multiplier, so F1MODELL's `MIN=-3.6 ;degrees`, `MAX=1` become -36..+10 spinner units; rear -25..0.

SAYS (evidence of whole-unit rounding): rustyAC `docs/oracle/car_oracle.md` §2.6, F2004 `CAMBER_LF/RF`: car file value 0.052359 rad (3.0 deg) -> after the setup-screen round trip 0.050614547 rad (2.9 deg); rear 2.0 -> 1.9 deg. READING: the file value is `3.0 x 0.017453` (the truncated constant) and `0.052359 / 0.0017453292 = 29.99998`, truncated to 29 units. Saved files agree: F2004 `CAMBER_LF -29`, `CAMBER_LR -19`; F138 `-29 / -24`; SF15-T `-25 / -19`; SF70H `-30 / -5` (the SF70H front -30 is exactly F1MODELL's `STATIC_CAMBER=-3.0` x 10).

So: value in 0.1 deg, range in degrees, `STEP=1` = one spinner unit = 0.1 deg. The same `STEP=1` with a fractional `MIN` appears in the Mazda (-3.8..0.8) and in a Formula Student car (`mur_2019`, https://gitlab.eng.unimelb.edu.au/fwongkwok/mur-assettocorsa, -5..-0.5), so it is the usual pattern, not a modder's slip.

Replace or add: SAYS (code, `suspension.rs`) `static_camber = -(STATIC_CAMBER * 0.017453)` read at load, sign flipped for odd wheels; the setup item targets the same field with `new_value = value / multiplier` at start. So the item **replaces** the file value; with the setup screen touched, the default becomes -2.9 / -1.9 deg (READING by analogy to the F2004 oracle).

What I could not explain: `docs/handoff/AC_CAR_check.md` line 216 and `ocd_first_lap-ac/ac_sf70h_car/REPORT.md` line 48 record "about 0 / -0.5 deg read in the game with the car standing". Per the above, the screen should show about -2.9 / -1.9, and link kinematics cannot move camber by 3 deg (3.2 below: about 0.014 deg/mm at the front). So that reading was probably another quantity or a slider moved before reading; recheck first (section 6).

### 2.5 TOE_OUT

SAYS (F1MODELL `suspensions.ini` line 28): "TOE_OUT=0.00050 ; Toe-out expressed as the length of the steering arm in meters". SAYS (rustyAC `docs/map/suspension.md` §5.8/§6): the setup item scales by 1e-5 and the body end of the steering rod is shifted `sign(refPoint.x) * toeOUT_Linear` metres in body x; "The resulting angle depends on the steering-arm length; the game never converts it to an angle." Code (`suspension.rs`): `let side = sign(self.data_rel_to_wheel.ref_point.x) * self.base.toe_out_linear;` then `reseat_distance_joint_local(joints[4], car_steer, tyre_steer)`. Car +x is the left side, so a positive value moves the rod's body end **outboard on both sides**.

Range in F1MODELL: front 0..100 units (0..1.0 mm, mode 2, 101 clicks), rear -120..120 (241 clicks).

READING, angle per unit (hand arithmetic from `suspensions.ini`, rotation about the kingpin axis through `WBTYRE_TOP` and `WBTYRE_BOTTOM`, tie-rod constraint to first order, yaw part of the rotation):

| axle | steer point relative to the kingpin pivot | rotation per metre of rod shift | yaw per unit (1e-5 m) | spec's value |
|---|---|---|---|---|
| front | `WBTYRE_STEER` shares x, y with `WBTYRE_TOP`, 0.0876 m ahead; kingpin tilt 10.5 deg | 11.8 rad/m | 0.0067 deg | atan(1e-5/0.0815) = 0.0070 deg |
| rear | shares x, y with `WBTYRE_BOTTOM`, 0.1286 m behind; kingpin tilt 36 deg | 9.1 rad/m | 0.0042 deg | atan(1e-5/0.1181) = 0.0049 deg |

So the spec's simple arm formula is 5 % (front) and 13 % (rear) high; ranges become front 0..0.67 deg, rear +-0.51 deg per wheel. Needs a two-point in-game check.

**Sign (READING, inference):** an outboard push on a steering arm that is **ahead** of the kingpin (front: `WBTYRE_STEER.z = +0.0838`, +z = forward) turns the wheel front outward: toe-out, matching the name. On this car's rear the arm is **behind** (`WBTYRE_STEER.z = -0.0907`), so a positive `TOE_OUT_LR/RR` turns the rear of the wheel outboard: **toe-in**. Consistency check on the Mazda: its rear arm is ahead (`WBTYRE_STEER.z = +0.14988`), its rear range is -170..0 and its default -70, i.e. negative (inboard push) = toe-in, which is what a rear-toe-in range would be. The spec (§2.2 row 12) takes positive rear = toe-out; flag it.

### 2.6 ROD_LENGTH and the ride height ratio

SAYS (code, `suspension.rs`): `let travel = dy + base.rod_length;` and `force = (travel * progressive_k + k) * travel`. SAYS (`docs/map/suspension.md` §5.9): "`ROD_LENGTH` shifts the spring's zero point, so a longer rod means more spring force at the same hub position."; "despite the name, this is not a suspension link length". SAYS (`heave_spring.rs`): the heave spring's own rod length is "Replaced every step by the mean of the two wheels' rod lengths unless both wheel springs are zero." SAYS (F1MODELL `suspensions.ini` line 17): "push rod length in meters. positive raises ride height, negative lowers ride height."

READING: with equal rods on both wheels of an axle, the corner spring, the heave spring and their progressive terms all depend on `dy + rod`; the equilibrium therefore has `dy + rod` unchanged and the hub-to-body offset moves by exactly the rod change: **rho = 1.0** at the hub, in both axles. Bump stops use `dy` without the rod (a margin shift, not a ride-height effect); packers use `travel` (no shift). The unit is 1e-4 m, so one 10-unit slider step (F1MODELL `STEP=10`) = 1 mm; range front 10..50 mm, rear -30..+40 mm.

Where rho is **not** 1 (READING, my arithmetic): AC aero reads each wing's height as the distance from its `POSITION` point to the plane through the three tyre contact points (`docs/map/aero.md`: "the height of the wing's own `POSITION` above the road plane under the wheels", not a suspension ride height). With the CG at 45.59 % front weight (`CG_LOCATION=0.4559`) and wheelbase 3.580 m, the front axle is 1.948 m ahead of the CG and the rear 1.632 m behind. A front rod change of `d` with the rear fixed pitches the body: the front wing (`POSITION z=+2.70`) moves by `d x (2.70+1.632)/3.58 = 1.21 d`, the rear wing (`z=-1.70`) by `-0.02 d`, the front diffuser point (`z=+0.10`) by `0.48 d`. So the aero sees a front-axle change amplified by about 1.2 at the front wing; the spec's `fit_ocd` boxes use ride heights, so check which point `rideHeight` telemetry reports.

### 2.7 WING

SAYS (`docs/map/aero.md`): "registers one setup item `WING_n` per wing, in degrees: it points at `inputAngle` when the wing has a controller, else at `angle`"; `ANGLE` is "degrees. Start value; later changed by setup, controllers, DRS"; `cl = lutAOA_CL(angleMult * angle + a) * clGain`, ground effect multiplies by `lutGH_CL(groundHeight)`. The doc "describes no scale factor, no addition to the base `ANGLE`, and no clamping" for the setup value. SAYS (`setup.rs`): multiplier 1.0, unit "deg".

So `WING_n = 14` means 14 deg, not an index and not an offset.

F1MODELL specifics (local files): `aero.ini` `WING_1` / `WING_2` (front) have `DYNAMIC_CONTROLLER_6/7` = MULT on `SPEED_KMH` with `wing_controller_highspeed.lut` (`250|1`, `300|0.87`); `WING_3` (rear) has `DYNAMIC_CONTROLLER_5` (MULT on `GAS`, `wing_controller_gasRW.lut`: `0|1.0`, `0.7|1.0`, `1|0.961`) and `DYNAMIC_CONTROLLER_8` (MULT on speed, same highspeed LUT); clamps `UP_LIMIT=30`, `DOWN_LIMIT=0`. READING: the angle that reaches the CL table is setup angle x speed factor x gas factor, so above 250 km/h the effective angle falls (0.87 at 300 km/h), and the spec's "AC's own aero fades above about 245 km/h" is this. The wing tables: `wing_front_AOA_CL.lut` runs -10..25 deg and peaks at 24 deg (0.899), then 0.873 at 25; `wing_front_AOA_CD.lut` rises from 0.068 at 18 to 0.150 at 25. The setup range goes to 30, beyond the table; behaviour past 25 is not verified. READING: the spec's finding "front wing optimum is the upper bound 30" may come from the polynomial fit or the clamp, not from a real lift gain; check with the AC wing model at 24, 27 and 30.

## 3. W1: the camber law

### 3.1 What camber the tyre sees

1. **Static part.** SAYS (code): `get_hub_world_matrix` multiplies the hub matrix by a rotation about the hub's z axis by `static_camber`: `Mat44f::create_from_axis_angle(&Vec3f::new(0.0, 0.0, 1.0), self.base.static_camber)`. SAYS (`docs/map/suspension.md` §5.9): "not in the geometry. It is a fixed rotation added in `getHubWorldMatrix` ..., on top of whatever camber change the links produce." So changing `CAMBER` does not change the kinematics (camber gain, bump steer, roll centre); it only offsets the angle the tyre and the graphics get. Setup `CAMBER` replaces the `STATIC_CAMBER` value (2.4).
2. **Kinematic part.** SAYS (`docs/map/suspension.md`): `TYPE=DWB` is a rigid hub on five distance joints (upper front and rear, lower front and rear, steering rod) built from the eight `WB*` points; "Caster, kingpin inclination, scrub radius, anti-dive/anti-squat, roll centre: no keys. They follow from the pick-up points." "The document gives no formula for camber change with travel or roll." The hub pose comes from the ODE solver; joints use `setERPCFM(0.3, baseCFM)`, i.e. soft constraints. The hub "sits upright at design height" at creation, so the links produce zero change at the design position and the sum there is the static value.
3. **Road-relative.** SAYS (code, `vanilla_tyre.rs`):
```rust
pub fn ks_calc_camber_rad(road_normal: &Vec3f, sus_matrix: &Mat44f) -> f32 {
    let dot = m[0][1]*road_normal.y + m[0][0]*road_normal.x + m[0][2]*road_normal.z;
    if dot > -1.0 && !(dot >= 1.0) { -asinf(dot) } else { -1.5707964 }
}
```
`sus_matrix` is the hub's world rotation (row 0 = axle), `road_normal` the contact normal. READING: the tyre camber is the angle between the wheel axle and the ground plane, so body roll and pitch relative to the road enter it automatically, on top of the hub kinematics. There is no left/right mirroring inside; it comes from the matrix.

So: `camber_tyre = static (setup CAMBER) + link kinematics (travel, roll, steer) + body attitude relative to the road`.

### 3.2 First-order camber gain for this car (READING, hand arithmetic, front view only)

Method: for each wishbone, the outer ball joint moves about the axis through its two inner pivots; I took the front-view direction of that motion and intersected the two normals (instant centre), then solved the rigid upright. Inputs: F1MODELL `suspensions.ini` hard points (x inboard, y up, z forward, relative to the wheel centre; the `RIM_OFFSET` shift of all x does not change the gain).

| axle | instant centre (front view) | camber change per mm of wheel-centre rise | per 25 mm |
|---|---|---|---|
| front | about 4.0 m inboard, 0.40 m above wheel centre | -0.0142 deg/mm (0.249 rad/m) | -0.36 deg |
| rear | about 1.76 m inboard, 0.11 m below wheel centre | -0.0326 deg/mm (0.569 rad/m) | -0.82 deg |

(Negative = more negative camber in bump.) Roll: wheel travel from roll is about `(track/2) x roll` (0.83 m front, 0.775 m rear), so the kinematic camber is about -0.21 deg (front) and -0.44 deg (rear) per degree of roll, while body roll adds +1 deg (outer wheel) relative to the road: net outer-wheel camber change about **+0.79 deg per deg of roll at the front, +0.56 deg at the rear**; the inner wheel gets the mirror image. The springs and rods put the static position close to design height, so standing compression should move camber by a fraction of a degree only (not computed). This is a front-view estimate; it ignores the pick-up sweep in plan (rear arms are strongly swept: 0.4 m between inner pivots), so the rear number in particular can be off by tens of percent. A five-distance-constraint solve (Newton on the 8 hard points, vertical travel and roll as inputs) would give the true curve; it is a 30-line script and would also pin the standing value.

Cross-reference: `ocd_first_lap-ac/docs/stage6/ac_model.md` cites Masouleh & Limebeer (2016, Fig. 4) for "about 0.1 deg camber change over 0-16 kN" on an F1 car; that is a different car and load range, so it is not directly comparable with the per-mm figures here.

### 3.3 The tyre's response to camber (SAYS, `tyre/sctm.rs` `VanillaSctm::solve`, PDB `SCTM::solve`; projectd-core `src/ProjectD/Car/TyreModel.cpp` has the same code under other names)

```rust
let cambered_slip_angle = sinf(camber_rad) * self.camber_gain + slip_angle;     // thrust
let mut camber_abs = camber.abs();
if !(camber >= 0.0 && cambered_slip_angle >= 0.0)
   && (!(0.0 >= camber) || !(0.0 >= cambered_slip_angle)) { camber_abs = -camber_abs; }
let camber_signed = -camber_abs;
if self.d_camber_curve.get_count() == 0 {
    let mut d_loss = camber_signed * self.dcamber0 - (camber_signed * camber_signed) * self.dcamber1;
    if -1.0 >= d_loss { d_loss = -0.9; }
    d_y += (d_y / (d_loss + 1.0) - d_y) * self.d_camber_blend;                   // blend = 1
}
// then d_y / (speed_sensitivity * slide_speed + 1) and the pure-slip curve
```

- Version gate (rustyAC `docs/map/tyre.md`): this is the VERSION >= 10 path; F1MODELL `tyres.ini` has `VERSION=10`. Older tyres use `camberGain * sin(camber) * roadVelocityX` and `getCamberedDy`. `dCamberBlend` is 1 (constructor value, never set by `setCompound`, `docs/oracle/tyre_oracle.md` §4).
- F1MODELL values (`tyres.ini`, all five compounds identical): `CAMBER_GAIN` 0.213 front / 0.260 rear, comment "Camber gain value as slipangle multiplayer. default 1"; `DCAMBER_0=1.4`, `DCAMBER_1=-13`. These are the same four numbers as the F2004 front/rear soft in the rustyAC oracle table (tyre_oracle.md §4), so the oracle's camber measurements apply to this car's camber constants.

READING, simplifying the sign logic: let `t = -|gamma|` when camber and effective slip angle have the same sign (or one is zero), `t = +|gamma|` otherwise; with `dcamber1 = -13`,

`D factor = 1 / (1 + 1.4 t + 13 t^2)`, gamma in rad.

Same sign (camber thrust adds to the slip-angle force, e.g. top toward the turn centre) raises grip; opposite sign lowers it. My arithmetic:

| camber | same sign (helpful) | opposite sign |
|---|---|---|
| 1 deg | +2.1 % | -2.8 % |
| 2 deg | +3.4 % | -6.1 % |
| 3 deg | +3.9 % | -9.8 % |
| 3.6 deg | +3.8 % | -12.2 % |
| 4 deg | +3.6 % | -13.9 % |

Maximum +3.9 % at 3.08 deg (`1.4 / 26` rad), falling back to +0 % at 6.2 deg. Check against the oracle: SAYS (`docs/oracle/tyre_oracle.md` §4, front soft, 4000 N, +-6 deg slip) camber 0 gives -+6981.2 N; camber -2 deg gives -7212.2 N and +6546.5 N; camber -4 deg gives -7186.9 N and +5973.8 N. Ratios: +3.3 % / -6.2 % at -2 deg (formula D only: +3.4 % / -6.1 %), +2.9 % / -14.4 % at -4 deg (formula: +3.6 % / -13.9 %). The formula reproduces the oracle to 0.1 to 0.7 percentage points; the remainder is the effective slip-angle shift (below).

Camber thrust: the force is the pure-slip curve at `alpha + camber_gain * sin(gamma)`, so 1 deg of camber acts like **0.213 deg (front) / 0.260 deg (rear) of extra slip angle**; at the knob extremes (-3.6 front, -2.5 rear) that is 0.77 deg and 0.65 deg, and in the linear range the force is `C_alpha x camber_gain x gamma`.

### 3.4 What this means for the MF5.2 terms (READING; not a fit)

- The AC grip term is not symmetric in camber: linear part `1 + 1.4|gamma|` for helpful camber, `1 - 1.4|gamma|` for unhelpful, curvature `-11 gamma^2` (helpful side). MF5.2 `PDY3` multiplies `gamma^2` and is symmetric, so it cannot carry the linear part. In MF5.2 the part that is odd in camber is the camber force offset `SVy = Fz (PVY3 + PVY4 dfz) gamma`, which moves the two slip-sign peaks by +-the same amount: that is the natural home of AC's +-`1.4 |gamma| mu Fz` peak shift **and** of the small-slip thrust `camber_gain C_alpha gamma`. One coefficient set cannot separate the two; they differ in size (thrust uses `C_alpha/Fz`, peak shift uses `1.4 mu`), so evaluate both at OCD's own tyre and load before choosing PVY3/PVY4. `PKY3` (cornering stiffness change with camber) has no AC counterpart in the SCTM code above (no camber term on the slope).
- The earlier row in `ocd_first_lap/docs/stage6/ac_model.md` ("Grip `D / (1 + gamma DCAMBER_0 - gamma^2 DCAMBER_1)`") is right as a formula but omits the sign rule that makes helpful and unhelpful camber differ; the "-3.6 deg is about +3.8 % peak grip" figure in the spec §1 is the helpful side only.

## 4. W3: differential items in `setup.ini`

SAYS (setup items, `setup.rs`): `DIFF_POWER` and `DIFF_COAST` (multiplier 0.01, unit "%"), `DIFF_PRELOAD` (1.0, "Nm"). SAYS (`docs/map/drivetrain.md` §4.7): "The three `DIFF_*` items are created only when `Drivetrain::hasDynamicControllers` ... is false."

| car | evidence | diff items |
|---|---|---|
| Ferrari F2004 (`ks_ferrari_f2004`, Kunos, Ferrari 70th Anniversary Pack) | rustyAC `docs/oracle/car_oracle.md` §2.6: `DIFF_POWER`, `DIFF_COAST` 0.2, 0.3 -> 0.19999999, 0.29999998; `DIFF_PRELOAD` 20 -> 21. Saved `Monza_2004.ini`: `[DIFF_COAST] VALUE=30`, `[DIFF_POWER] VALUE=20`, `[DIFF_PRELOAD] VALUE=2` | **yes**: power 20 %, coast 30 %, preload 21 Nm at the car's defaults (preload `VALUE=2` fits a click index: round trip 20 -> 21 means a stepped grid; its MIN and STEP I did not see) |
| Lotus 98T (`lotus_98t`, Kunos, added in update 0.21: bsimracing.com/?p=50281, "New content: Classic Team Lotus Type 98T ... (KS quote)") | saved `lotus_98t/imola/Qualify.ini`: `DIFF_COAST 45`, `DIFF_POWER 55`, `DIFF_PRELOAD 90` | **yes**, same three section names |
| Ferrari SF70H (`ks_ferrari_sf70h`) | F1MODELL `setup.ini` (read in full: no `DIFF` section; `USE_GEARSET=0`); saved `1.06.ini` has none | **no** |
| Ferrari SF15-T (`ks_ferrari_sf15t`) | saved `Red Bull.ini`: no `DIFF_*` (has `MGUK_DELIVERY`, `MGUK_RECOVERY`, `MGUH_MODE`, `BRAKE_ENGINE`) | **no** (from a saved setup; I did not see its `setup.ini`) |
| Ferrari F138 (`ks_ferrari_f138`) | saved `Zandvoort.ini`: no `DIFF_*`, but gears and `FINAL_RATIO` present | **no** (same caveat) |

I did not see the F2004's or the 98T's `setup.ini` itself. A saved setup lists the items the game wrote, and an item exists only if `setup.ini` has its section (`Spinner::of` returns none otherwise), so presence in the saved file is good evidence of the section.

**What `ctrl_single_lock.ini` is for.** SAYS (`docs/map/drivetrain.md` §4.2, §5.1): it is "RWD only, if exists", found "by file presence, not by a key in drivetrain.ini"; each step `stepControllers` sets "`diffPowerRamp = diffCoastRamp = 0`, `diffPreLoad = eval()`"; 12 of 113 stock cars ship it, 10 load it. The LSD law (same doc): `lock = ratio x diffPowerRamp x Tin` (power) or `ratio x diffCoastRamp x Tin` (coast), `lock += diffPreLoad`. So with the controller present the lock is **preload only, in Nm, set by the controller**, and `[DIFFERENTIAL] POWER=0.15 / COAST=0.30 / PRELOAD=150` in `drivetrain.ini` are overwritten every step. The same doc says it "never states that `ctrl_single_lock.ini` alone sets `hasDynamicControllers`, so removal of the `DIFF_*` items on single-lock RWD cars is an inference." (the tool's wording of the doc's caveat).

F1MODELL `ctrl_single_lock.ini` (local): `CONTROLLER_0` INPUT=GEAR, ADD, `gear_start.lut` (index 0..8: 0, 150, 100, 100, 100, 80, 50, 10, 10); `CONTROLLER_1` INPUT=GAS, MULT, `difflock_brake_mult.lut` (0|0.2, 0.15|0.3, 0.5|0.4, 1|1); `CONTROLLER_2` INPUT=GEAR, MULT, `difflock_gear_mult.lut` (0|1, 1|12.69, 2|10.50, 3|7.82, 4|6.91, 5|9.28, 6|5.44, 7|4.65, 8|4.10); filters 0.99 / 0.998 / 0.9. READING (if index n = n-th gear): lock torque is about `gear_start[g] x gear_mult[g] x gas_mult(gas)`, e.g. 1st 1900 Nm at full throttle (380 Nm at zero), 3rd 780 Nm (156), 5th 740 Nm (148), 8th 41 Nm (8). That is a throttle-and-gear-scheduled preload of 8 to 1900 Nm, not the constant 0.15 / 0.30 / 150 of the OCD replica. If the index is the game's internal one (0 = reverse, 1 = neutral) the numbers shift by one gear; not resolved.

## 5. Not found or not verified

- No Kunos-authored text for setup units, `SHOW_CLICKS` or `STEP`; everything above is from decompiled code, stock data and saved files.
- Click size of the on-screen slider in plain mode (STEP or one unit): `setup.rs` does not show the widget.
- Whether `[DISPLAY_METHOD] SHOW_CLICKS` gates the per-item modes (the code takes a `clicks` flag; I did not see where it is set).
- Float edge: `-3.6 / 0.1` and `3.0 x 0.017453 / 0.0017453292` sit at integer boundaries in f32; the lowest camber step may be off by one unit (0.1 deg).
- How `rideHeight` telemetry and the spec's 45 / 90 mm are measured relative to the axle or the wing points.
- Whether SF15-T and F138 ship `ctrl_single_lock.ini`.
- The camber-gain numbers in 3.2 (hand, front view).

## 6. In-game checks (one session), ordered by value

1. Setup screen, front/rear camber: displayed default (expect -2.9 / -1.9 deg), slider click (expect 0.1 deg), min and max (expect -3.6..+1.0 and -2.5..0). Telemetry `camberRAD` at standstill (rad; sign) for the default and for two other values. Settles the "about 0 / -0.5" reading.
2. Toe at two values per axle, e.g. index 0 and 100 front, -100 and +100 units rear: read wheel heading (or the screen) and note toe-in or toe-out. Settles the rear sign and the deg/unit.
3. `rideHeight` telemetry at two rod values per axle (e.g. front 100 and 300 units, rear -100 and 200): expect +1.0 mm per 10 units at the hub; compare with the reported value.
4. Rod slider click: 1 mm (`STEP=10`) or 0.1 mm.
5. One front wing at 14, 24 and 30 on a speed run: lift or downforce telemetry, to see whether 30 gains anything over 24.
6. Optional: look at the car in a copy without `ctrl_single_lock.ini` to see whether behaviour changes (proves the controller is live; the setup screen will not grow diff items because `setup.ini` has no sections for them).

## 7. Implications for us (interpretation)

1. **Camber knob.** Use 0.1 deg units: front 47 levels (-36..+10), rear 26 (-25..0), not 1 deg; the spec's "camber coarsest, 6 and 3 levels" (decision O3) rests on reading `STEP=1` as 1 deg and should be dropped; the coarsest grids are then the springs (5 and 8 levels). Snap camber to 0.1 deg and let the narrowed box [-3.6, 0] keep 37 levels.
2. **Camber zero point.** The ini value replaces `STATIC_CAMBER`; with the setup screen touched the default is -2.9 / -1.9 deg. The replica's camber 0 is not supported by any source; keep it flagged until check 1 returns.
3. **Camber effect in OCD.** AC's gain from camber is two things (thrust of 0.213 / 0.260 x camber as slip angle; an asymmetric grip factor up to +3.9 %). OCD's MF5.2 `PDY3` cannot reproduce the asymmetry; the part odd in camber belongs in `PVY3/PVY4`. If the mapping is not done, report camber as qualitative as the spec already allows; the -0.68 s front-camber effect then has no AC calibration.
4. **Rod to ride height.** rho_f = rho_r = 1.0 at the hub (`docs/specs/AC_CAR_knobs.md` §2.7 can move from "inferred" to "code-backed"); but the aero heights are measured at the wing points on the road plane, so the front wing's height changes about 1.2 times the front-axle change. The R4 fit boxes should be checked against that.
5. **Toe.** Unit 1e-5 m is confirmed. Angle per unit: front about 0.0067 deg, rear about 0.0042 deg (spec 0.0070 / 0.0049); rear sign is probably toe-in for positive values. Until check 2, keep rear toe small in the search or treat its sign as unknown; effects were at most 0.23 s anyway.
6. **Wing.** Degrees, absolute, inside speed and gas controllers. The front-wing CL table peaks at 24 deg and stops at 25; the front-wing bound at 30 and its "optimum at the bound" need the check in section 6.5 before they are trusted as a physical result.
7. **`.ini` export.** Mode-2 items (springs, ARBs, toe, dampers) are saved as an index from `MIN` in `STEP`; mode-0 items (rods, camber in 0.1 deg, wings, packers, bias, bump-stop rate) as the value. `to_ac_ui()` can output both now.
8. **Differential.** SF70H has no differential item and its real lock is a gear-and-throttle-scheduled preload of 8..1900 Nm; the replica's 0.15 / 0.30 / 150 is not what AC runs. This supports Ibrahim's decision O2 (replace the LSD pair by dampers) and means no "AC default" exists for the two LSD knobs, so a comparison against 0.15 / 0.30 (spec §2.5 diagnostic) would be against a number AC does not use.

## 8. Source list

- rustyAC, https://github.com/thesupersupersigma/rustyAC at `5879410036a43f851af7dec0ef33aababb8f9696` (27 Nov 2026): `crates/rustyac-physics/src/car/setup.rs`, `car/suspension.rs`, `car/heave_spring.rs`, `tyre/sctm.rs`, `tyre/vanilla_tyre.rs`, `tyre/data.rs`; `docs/map/suspension.md`, `aero.md`, `drivetrain.md`, `car.md`, `tyre.md`, `tyre_ini_keys.md`, `tyre_oracle.md`; `docs/oracle/car_oracle.md`, `tyre_oracle.md`.
- projectd-core, https://github.com/ColleyLi/projectd-core (`develop` 08f5e364ad45f618b51935e302edb19fa5121918), `src/ProjectD/Car/TyreModel.cpp` (`SCTM::solve`), `Tyre.cpp` (`setCompound`, `initCompounds`).
- Kunos Mazda MX-5 Cup ND2 data, https://github.com/daniruiz/AC_MAZDA_MX5-ND2 `ks_mazda_mx5_cup_nd2/data/setup.ini`, `suspensions.ini` (branch master, read 2026-11-28; commit not recorded).
- Saved setups, https://github.com/jankeesv/assetto-corsa-car-setups at `258894873835df5c0ce3044d3c5a3b5df6d43d22`: `ks_ferrari_sf70h/ks_red_bull_ring/1.06.ini`, `ks_ferrari_f2004/monza/Monza_2004.ini`, `ks_ferrari_sf15t/ks_red_bull_ring/Red Bull.ini`, `ks_ferrari_f138/ks_zandvoort/Zandvoort.ini`, `lotus_98t/imola/Qualify.ini`.
- Formula Student car data, https://gitlab.eng.unimelb.edu.au/fwongkwok/mur-assettocorsa `mur_2019/data/setup.ini` at `3eff3dd3bb0c795fd25163a424f9258fb702b3ac`.
- CSP / AC Dev Docs, https://docs.assetto.cn/en/car/physics/suspension and `/setup-controllers` (no unit definitions), https://github.com/AssettoCN/ac-docs.
- Ferrari 70th Anniversary Pack contents (F2004, SF70H): Steam store page https://store.steampowered.com/app/675590 and https://gtplanet.net/ferrari-70th-anniversary-car-pack-now-available-assetto-corsa (via search summary; I did not open them).
- Lotus 98T by Kunos: https://bsimracing.com/?p=50281 ("Kunos Simulazioni released update 0.21 ... Classic Team Lotus Type 98T").
- Local files: `/Users/ibrahimkhaled/Downloads/F1MODELL/{setup,suspensions,aero,tyres,drivetrain,ctrl_single_lock}.ini`, `{gear_start,difflock_gear_mult,difflock_brake_mult,wing_controller_highspeed,wing_controller_gasRW,wing_front_AOA_CL,wing_front_AOA_CD,wing_rear_AOA_CL}.lut`; `docs/specs/AC_CAR_knobs.md` §2.2, §2.7, §9; `docs/handoff/AC_CAR_check.md`; `/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-ac/docs/stage6/ac_model.md`, `docs/setup_coverage.md`, `ac_sf70h_car/REPORT.md` line 48.
