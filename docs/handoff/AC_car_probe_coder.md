# AC car probe: brake torque, engine power and setup clicks (tests 1, 2 and 3), coder report

28 Nov 2026. Nothing committed, no training, `ocd_first_lap*` untouched (the `-f1` checkout was only on `PYTHONPATH` for the replica tests), at most 2 processes of mine at a time. Tests 1 (brake) and 2 (power) were run in the real game on 29 Nov and are unchanged. **Test 3 (setup clicks) was finished on 29 Nov (second coder pass, §5) and has not been run in the real game.** Everything of test 3 is verified against a fake AC that speaks the plugin's protocol with the real packet field names and units (checked on `runs/ac/network-check-005.jsonl`) and that "loads" the written setup files.

## 1. Files

New package `rlsetup/assetto/car_probe/` (`python -m rlsetup.assetto.car_probe`):

| module | role |
|---|---|
| `config.py` | `ProbeConfig`: guards and test parameters, PLACEHOLDER marked; `DEFAULT_TESTS = brake,power`, `STUB_TESTS = setup` |
| `trace.py` | packet -> columns (units checked on real samples), assist-key scan, `Trace` |
| `track.py` | longest straight from the live `get_track_info` (smoothed curvature, wraps the start line) |
| `control.py` | `StraightRun`: warm-up, full throttle, brake / stop, abort; the distance rule and every guard; no sockets |
| `link.py` | UDP link (every packet validated and loggable, seven-key AC Gym command, release on every exit), `safe_stop`, `Teleport` (the CSP `rl_teleport` file channel) |
| `session.py` | preflight, teleported run, `moving_flow`, `finish` (fits + recommendations) |
| `fits.py`, `analysis.py` | decel / acceleration vs speed, brake-torque and turbo-variant fits |
| `replica.py` | the same maneuvers on our AC backend (`rlsetup.ac.car.make_ac_backend`, turbo variants `jad` / `ctrl_turbo0`) |
| `report.py` | value to set + exact file and `AcCarConfig` parameter, plain-text summary |
| `cli.py` | offline plan (default), `--execute`, `--analyze FILE` |
| `setups.py`, `static_fits.py`, `constants.py` | test 3: setup files (`SetupBounds`, plan, template renderer, writer), camber / toe / rod / wing fits, replica numbers (§5) |

Also: `platforms/windows/ac/ac_car_probe.ps1` (launcher, pattern of `ac_calibrate_f1r5.ps1`), a README section in `platforms/windows/ac/README.md`, `tests/test_ac_car_probe.py`, `tests/ac_probe_fake.py` (fake AC: UDP-socket stand-in, stadium track, 1-D car with known brake / power, teleport stand-in).

## 2. How to run

```
python -m rlsetup.assetto.car_probe                       # offline plan: straight, runs, guards, outputs. Opens no socket
powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 [-Plan] [-HeightM 12.3] [-NoReplica]
python -m rlsetup.assetto.car_probe --execute --calibration runs\windows\ac\steering.json --teleport-dir <AC>\apps\lua\rl_teleport --output runs\windows\ac\car_probe_<stamp>.json
python -m rlsetup.assetto.car_probe --analyze runs/windows/ac/car_probe_<stamp>.json   # Mac: finish the replica comparison (PYTHONPATH=<ocd_first_lap-f1>)
python -m rlsetup.assetto.car_probe --tests setup         # offline plan of test 3: the 11 files and the in-game steps (-Tests setup -Plan in the launcher)
```
Output (never overwritten, all three paths reserved before any network activity): `<name>.json` (full result with the sample traces), `<name>_summary.txt`, `<name>_trace.jsonl` (every packet). Two brake pedals: `--set brake_pedals=1.0,0.4` (through the launcher: `-ExtraArgs @('--set','brake_pedals=1.0,0.4')`, because `powershell -File` splits values with a comma).

**What the user does:** ABS / TC / stability OFF and automatic gearbox ON (answers YES, or `--assists-off-confirmed`), at the controls (GO, or `--at-controls`), one Enter per run. The car must stand within 400 m of the straight's start (the teleport needs the road height) or `-HeightM` is passed.

## 3. What each test does and outputs

1. **Brake.** Teleport to the start of the longest straight at 100 km/h, 1 to 3 s speed-PI warm-up until the gearbox settles, full throttle, then full brake at the planned point, down to 100 km/h, then a stop. Output per run: peak and mean decel (g), decel vs speed in 20 km/h bins, distance. Replica: the same maneuver at `brake_torque_total_Nm` 3900 / 7800 / 15600 from the same start and brake-onset speed; rms decel error per candidate, the best with its error (g and % of the mean decel) and whether it is separated from the runner-up (>= 0.05 g), plus a continuous scan (17 values, parabola in log torque) for a number between the candidates. Maps to `AcCarConfig.brake_torque_total_Nm` (`rlsetup/ac/data.py`; per process `RLSETUP_AC_CONFIG`).
2. **Power.** Same straight, from 100 km/h, full throttle in the car's own gears. Acceleration vs speed, time to 150 / 200 / 250 / 300 km/h, upshift speeds, top speed. Replica in both turbo variants (`jad` = `AcCarConfig.turbo = 'ac'`, 758 kW; `ctrl_turbo0` = rpm x gear boost target of `F1MODELL/ctrl_turbo0.ini`, about 531 kW, installed on one backend instance only, never in the shared classes); best variant by rms error, the measured / replica wheel-force ratio. A `ctrl_turbo0` win has **no config parameter** (`AcCarConfig.turbo` takes `ac` / `steady` / `linear`): the report says "code change needed" with where (replica powertrain turbo block), it does not invent a parameter. The brake run's own full-throttle phase is also fitted.
3. Setup clicks (`--tests setup`): §5.

The straight limits the top speed: braking starts when the straight left equals the planned stop distance (11 m/s2 x pedal, then a 5 m/s2 stop, plus 60 m). With the replica on **Barcelona's 873 m usable straight** the brake test starts braking at **about 291 km/h (jad) or 270 km/h (ctrl_turbo0)**, with pedal 0.4 about 248 / 238 km/h, not 300 (the "or the max reachable" case of the brief). Monza's straight gives 316 / 289 km/h. The fit compares at the measured onset speed, so a lower top speed is fine.

## 4. Guards (calibration.py pattern)

Confirmations before any socket use; server must be 100 / 25 Hz with server-side vJoy; car must be `ks_ferrari_sf70h` (override flag); `autoShifterOn` must be 1; steering map identity verified; telemetry at 25 Hz checked; nothing is sent before the run starts (read-only blocks send only `connect` / `disconnect`). During a run: tyres off the track, lateral offset > 4 m, heading error > 0.2 rad, speed > 100 m/s, stall, run > 60 s, telemetry silent > 0.5 s, a gap > 0.25 s, a counter regression, a duplicate or an invalid packet all abort. Abort = moderate braking, neutral steering, bounded loop, then release (acc = brake = -1) on the freshest counter, twice, then `disconnect`; the same on any exception and on Ctrl+C. **If the link is lost the final command holds a moderate brake with the throttle released**, because the server has no watchdog and a car that cannot be watched should not coast or accelerate (differs from `calibration.py`, which releases the brake too; stationary there). A refusal before the first command sends nothing at all.

**ABS / TC state:** the plugin's packet has no such field (checked: 90 fields in the real sample). The probe scans every packet for `abs` / `tc` style keys and refuses if one is on; otherwise it relies on the user's confirmation (recorded in the result) and a heuristic: if no front wheel ever slips beyond 0.2 in a full brake (ABS holds about 0.12) the result carries "ABS suspected", confidence low, and a warning.

## 5. Test 3: setup clicks (`--tests setup`), finished 29 Nov 2026

**Purpose:** do the clicks of the game's setup screen give what `rlsetup/ac/translate.py` / `docs/research/AC_setup_units.md` assume: static camber per click (0.1 deg per unit, zero offset), static toe per click (deg per unit, sign of the rear item), ride height per rod unit, front-wing downforce at speed.

**What the human does** (printed by `-Plan`; the same steps for every file):
1. Once, in the game: Setup screen, reset to the default, Save as `rlprobe_template`.
2. Start the probe (`ac_car_probe.ps1 -Tests setup`), answer YES / GO (only asked when the car is driven).
3. For each of the **11 files** (the probe prints the name): Garage > Setup > Load > that file > Drive, let the car stand still, press Enter in the terminal.
4. The default and the two wing files also run: the probe teleports the car onto the straight, holds 250 km/h for 5 s and stops (keep the AC window uncovered).
5. Read `_summary.txt`. With `-ExtraArgs @('--setup-items','camber,toe,rod')` there are 9 files and the car is never driven (no YES / GO, no teleport app).

**The 11 files** (`setups.plan_setups`, defaults of `ProbeConfig`, all PLACEHOLDER sizes): default; camber front / rear change together in opposite directions (front -1.0 deg and rear +1.0 deg, then the reverse; clipped to setup.ini MIN / MAX, snapped to the grid); toe front 0 / rear +100 units, then front 100 / rear -100; rod front +-100 and rod rear +-150 units (one axle per file: the body pitch then says which axle moved); front wing 24 and 30 deg (default 14). Camber and toe change both axles in one file so each is 3 points per axle; the camber wheel-order check is then a two-variable least-squares fit (`static_fits.cross_terms`): the front camber must not move with the rear item. Files are made from the **template saved by the game**: the writer replaces only the varied `VALUE=` lines (left = right), the rest of the text is the game's. Without a template the probe asks; answer `partial` for our 15-knob text (UNVERIFIED that the game loads it).

**Hard rule (Ibrahim), kept and tested end to end:** `setups.SetupBounds` is built from F1MODELL's `setup.ini` (62 items, MIN / MAX / STEP / SHOW_CLICKS, camber label 0.1); `write_files` renders and checks ALL values of ALL files (inside MIN..MAX, on the grid, mode-2 items whole spinner positions, unknown items refused) **before the first file is written**; one violation (also in the template) writes nothing and the run is refused before any command. The planner snaps to the grid and clips to MIN..MAX. `rlsetup/ac/setup_file.py` (another agent, 29 Nov) imports `SetupBounds` / `ItemBounds` from `setups.py`; their interface is unchanged.

**Flow** (`session.setup_flow`, `cli._setup_test`): preflight (telemetry 25 Hz, steering calibration needed; aids / GO / server / teleport only when the car is driven) > template > plan > bounds check of all files > write to the track folder and `generic` > per file: prompt, standing block (`measure_static`: 1 s still, then 50 samples at speed < 0.05 m/s with released pedals), "nothing changed against the default" check with a re-load prompt (up to 3 attempts), and for the three driving files the wing run (200 km/h teleport, speed PI to 250 km/h, 5 s hold, stop; `StraightRun` kind `wing`, unchanged). Answers at the prompt: Enter, `skip`, `q`. A failed block is a warning and exit code 2, not a crash; the pedals are released on every exit as before.

**Fits** (`static_fits.py`, `analysis.analyze_statics / analyze_wing`, `report.recommendations`): camber slope and zero offset per axle (`camber_zero_offset_deg`); toe deg per unit per wheel and sign per axle (`toe_deg_per_unit_front/rear`, `toe_sign_front/rear`; the handedness is fixed by the front axle); rod to ride height by suspension travel, body pitch and CG height + pitch (`rod_to_height_front/rear`); static checks of the default car (mass, weight share, CG height, rake, radius); wing downforce per angle against the replica **held at the speed the car really had in the window** (`replica.hold_speed`; fixed on 29 Nov: it used the nominal 250 km/h) and the AC wing law's best angle offset (`wing_angle_offset_deg`). `summary_text` has a SETUP CLICKS block with every measured file.

**PLACEHOLDER, not verifiable without the game:** (1) that a loaded setup is applied when the car leaves the garage (the flow loads, drives out, then measures); (2) that the telemetry is live and the car stands below 0.05 m/s for 3 s in the pit lane with released pedals (`static_speed_mps`); (3) that the `rlprobe_*` files show in the Load list of the `<track>-<layout>` or `generic` folder (the track folder name `<track>-<layout>` is a guess unless that folder already exists); (4) the template-based files load (partial files even less so); (5) the 5 s hold at 250 km/h fits the straight (Barcelona: the hold is cut short if not, the probe uses what it has); (6) the wheel heading vectors' handedness for toe (flagged by `handedness` in the fit); (7) the sizes of all variations and `wing_hold_s`, `wing_start_kmh`, `static_*`; (8) the teleport height from the pit lane (`-HeightM` if refused); (9) whether the plugin's `cgHeight` moves with the rod (the fit says which estimator it used).

## 6. Test results (actual, 29 Nov 2026 after the test 3 pass)

| run | result |
|---|---|
| `PYTHONPATH=<ocd_first_lap-f1> .venv/bin/python -m pytest -q tests/test_ac_car_probe.py tests/test_ac_turbo.py tests/test_acknob_space.py` | **99 passed** in 9.9 s |
| `tests/test_ac_car_probe.py` alone with the replica | **79 passed** in about 9 s (3 repeats, same) |
| same, default venv (stock `ocd_lap`, replica unavailable) | **75 passed, 4 skipped** in 6.2 s (the 4 replica tests skip with the reason) |
| neighbours (`test_ac_calibration`, `_telemetry`, `_driving`, `_management`, `_preflight`, `test_provenance`, `test_setups`) | 163 passed |

Covered for tests 1-2: unchanged (fits on synthetic traces, straight finder, run phases and guards, link validation, command format, end to end `execute` on the fake game, plan mode, launcher flags, replica self-consistency). Covered for test 3 (new): the plan (11 files, axle pairing, no wing = nothing drives, bad config refused); setup file values computed by hand (camber -36 -> VALUE -36, toe rear -100 -> index 20, ...); the decoding of every probe item agrees with setup.ini; the hard rule end to end (a template value below MIN or off the grid refuses before any file or command; six bad values in `write_files`); CRLF template stays CRLF; folder choice; **the full flow on the fake game** (it reads the files the probe wrote, left = right, both folders, and changes the fake car): camber slope 0.1 deg per unit and the zero offsets (+0.4 / -0.3 deg) recovered with the wheel-order check, toe 0.0065 / 0.0045 deg per unit and the signs (+1 / -1), rod 1.0 / 0.9 by travel, pitch and attitude, static mass and weight share, wing downforce vs 0.5 rho v^2 CzA within 5 %, the recommendations with their `AcCarConfig` parameters, `--analyze` round trip; setup test without wing (9 files, no YES / GO, no teleport app, only released pedals sent); missing calibration / teleport app refused; template asked for and `partial` fallback; a forgotten load noticed and measured again (and `keep`); a car that does not stand still measured again; a block that fails after all attempts (warning, exit code 2); `q` and `skip`; the plan text with the in-game steps; with the replica: the wing comparison held at the measured speed, the angle offset, the recommendation.

## 7. Unsure / for you

- **Tests 1 and 2 ran in the real game on 29 Nov; test 3 has not.** The fake reproduces the protocol, not AC. First live run of test 3: `-Tests setup -Plan`, then `-Tests setup -ExtraArgs @('--setup-items','camber')` (3 files, no driving) to see whether the game loads the files and the standing block works; then the full 11.
- **Brake torque may not separate on a grip-limited full brake** (replica front slip ratio 0.69 at 7800 and 1.0 at 15600: both near the tyre limit at speed). The result carries a `discriminates` flag; a pedal 0.4 run (`--set brake_pedals=1.0,0.4`; launcher: `-ExtraArgs @('--set','brake_pedals=1.0,0.4')`; about 1.2 g vs 2.5 g at x2 / x4) is below grip and tells the torque directly. I left the default at the brief's full brake; I recommend running both.
- `ctrl_turbo0` as the boost target is my reading (AC_CAR_check §1.4), unverified; the gear index is taken as `gear + 1` (first gear = 1), the game's own table index is not resolved.
- Teleport height: from the car's current position + 0.3 m (PLACEHOLDER) for the first run, then the height measured on the straight. If the car is far from the straight the probe refuses and asks for `-HeightM`.
- Straight finder thresholds (curvature 5e-4 1/m, 30 m smoothing, 600 m minimum) are PLACEHOLDERS; on Barcelona it picks station 4583 m, 878 m (starts just before the line, curvature up to 4e-4 at its ends).
- AC's window must stay uncovered while the terminal asks for Enter (the plugin only drives vJoy when the window counts as active; `INACTIVE_ONLY_WHEN_COVERED=1` is set by `install_ac_plugin.ps1`); the launcher cannot enforce it.
- The PowerShell launcher could not be executed here (no PowerShell on the Mac); it is checked statically (flags, paths, brackets) and follows `ac_calibrate_f1r5.ps1`.
- The replica comparison needs `ocd_first_lap` on `sf70h-f1` and Jad's `accar` on the PC; without them the probe records and `--analyze` finishes on the Mac.
