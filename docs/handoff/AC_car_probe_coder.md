# AC car probe: brake torque and engine power (tests 1 and 2), coder report

28 Nov 2026. Nothing committed, no training, `ocd_first_lap*` untouched (the `-f1` checkout was only on `PYTHONPATH` for the replica tests), at most 2 processes of mine at a time. **Scope was cut by the coordinator mid-task: tests 1 (brake) and 2 (power) are finished; test 3 (setup clicks) is a marked STUB.** Never run in the real game (no AC here): everything is verified against a fake AC that speaks the plugin's protocol with the real packet field names and units (checked on `runs/ac/network-check-005.jsonl`).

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
| `setups.py`, `static_fits.py`, `constants.py` | **test 3 STUB, UNTESTED, not run by `--execute`** (see §5) |

Also: `platforms/windows/ac/ac_car_probe.ps1` (launcher, pattern of `ac_calibrate_f1r5.ps1`), a README section in `platforms/windows/ac/README.md`, `tests/test_ac_car_probe.py` (61 tests), `tests/ac_probe_fake.py` (fake AC: UDP-socket stand-in, stadium track, 1-D car with known brake / power, teleport stand-in).

## 2. How to run

```
python -m rlsetup.assetto.car_probe                       # offline plan: straight, runs, guards, outputs. Opens no socket
powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 [-Plan] [-HeightM 12.3] [-NoReplica]
python -m rlsetup.assetto.car_probe --execute --calibration runs\windows\ac\steering.json --teleport-dir <AC>\apps\lua\rl_teleport --output runs\windows\ac\car_probe_<stamp>.json
python -m rlsetup.assetto.car_probe --analyze runs/windows/ac/car_probe_<stamp>.json   # Mac: finish the replica comparison (PYTHONPATH=<ocd_first_lap-f1>)
```
Output (never overwritten, all three paths reserved before any network activity): `<name>.json` (full result with the sample traces), `<name>_summary.txt`, `<name>_trace.jsonl` (every packet). Two brake pedals: `--set brake_pedals=1.0,0.4`.

**What the user does:** ABS / TC / stability OFF and automatic gearbox ON (answers YES, or `--assists-off-confirmed`), at the controls (GO, or `--at-controls`), one Enter per run. The car must stand within 400 m of the straight's start (the teleport needs the road height) or `-HeightM` is passed.

## 3. What each test does and outputs

1. **Brake.** Teleport to the start of the longest straight at 100 km/h, 1 to 3 s speed-PI warm-up until the gearbox settles, full throttle, then full brake at the planned point, down to 100 km/h, then a stop. Output per run: peak and mean decel (g), decel vs speed in 20 km/h bins, distance. Replica: the same maneuver at `brake_torque_total_Nm` 3900 / 7800 / 15600 from the same start and brake-onset speed; rms decel error per candidate, the best with its error (g and % of the mean decel) and whether it is separated from the runner-up (>= 0.05 g), plus a continuous scan (17 values, parabola in log torque) for a number between the candidates. Maps to `AcCarConfig.brake_torque_total_Nm` (`rlsetup/ac/data.py`; per process `RLSETUP_AC_CONFIG`).
2. **Power.** Same straight, from 100 km/h, full throttle in the car's own gears. Acceleration vs speed, time to 150 / 200 / 250 / 300 km/h, upshift speeds, top speed. Replica in both turbo variants (`jad` = `AcCarConfig.turbo = 'ac'`, 758 kW; `ctrl_turbo0` = rpm x gear boost target of `F1MODELL/ctrl_turbo0.ini`, about 531 kW, installed on one backend instance only, never in the shared classes); best variant by rms error, the measured / replica wheel-force ratio. A `ctrl_turbo0` win has **no config parameter** (`AcCarConfig.turbo` takes `ac` / `steady` / `linear`): the report says "code change needed" with where (replica powertrain turbo block), it does not invent a parameter. The brake run's own full-throttle phase is also fitted.
3. Setup clicks: STUB.

The straight limits the top speed: braking starts when the straight left equals the planned stop distance (11 m/s2 x pedal, then a 5 m/s2 stop, plus 60 m). With the replica on **Barcelona's 873 m usable straight** the brake test starts braking at **about 291 km/h (jad) or 270 km/h (ctrl_turbo0)**, with pedal 0.4 about 248 / 238 km/h, not 300 (the "or the max reachable" case of the brief). Monza's straight gives 316 / 289 km/h. The fit compares at the measured onset speed, so a lower top speed is fine.

## 4. Guards (calibration.py pattern)

Confirmations before any socket use; server must be 100 / 25 Hz with server-side vJoy; car must be `ks_ferrari_sf70h` (override flag); `autoShifterOn` must be 1; steering map identity verified; telemetry at 25 Hz checked; nothing is sent before the run starts (read-only blocks send only `connect` / `disconnect`). During a run: tyres off the track, lateral offset > 4 m, heading error > 0.2 rad, speed > 100 m/s, stall, run > 60 s, telemetry silent > 0.5 s, a gap > 0.25 s, a counter regression, a duplicate or an invalid packet all abort. Abort = moderate braking, neutral steering, bounded loop, then release (acc = brake = -1) on the freshest counter, twice, then `disconnect`; the same on any exception and on Ctrl+C. **If the link is lost the final command holds a moderate brake with the throttle released**, because the server has no watchdog and a car that cannot be watched should not coast or accelerate (differs from `calibration.py`, which releases the brake too; stationary there). A refusal before the first command sends nothing at all.

**ABS / TC state:** the plugin's packet has no such field (checked: 90 fields in the real sample). The probe scans every packet for `abs` / `tc` style keys and refuses if one is on; otherwise it relies on the user's confirmation (recorded in the result) and a heuristic: if no front wheel ever slips beyond 0.2 in a full brake (ABS holds about 0.12) the result carries "ABS suspected", confidence low, and a warning.

## 5. Test 3 stub (TODO for the other agent)

`--tests setup` prints and records the stub notice and runs nothing; the offline plan lists the planned files flagged STUB. Written but **untested, not called by `execute`**: `setups.py` (setup-file writer on a template saved by the game or on `ACSetup.saved_values()`, Documents path detection, plan of 16 files), `static_fits.py` (camber / toe / rod fits, static checks, wing summary), `session.setup_flow`, `cli._setup_test`, `analysis.analyze_statics` / `analyze_wing`. **Kept and tested because it was Ibrahim's hard rule:** `setups.SetupBounds` is built from F1MODELL's `setup.ini` (62 items, MIN / MAX / STEP / SHOW_CLICKS, camber label 0.1) and `write_files` renders and checks ALL values of ALL files (inside MIN..MAX, on the grid, mode-2 items whole spinner positions, unknown items refused) **before the first file is written**; one violation writes nothing. Verified on 6 bad values (rod 255, wing 31, toe 50.4, rear camber +3, rear rod -125, rear toe 121) and on a template with a below-MIN value. Varied values are snapped to the grid by the planner. Still unknown: whether the game loads our partial 15-knob files (a template saved by the game is the safe base).

## 6. Test results (actual)

| run | result |
|---|---|
| `PYTHONPATH=<ocd_first_lap-f1> .venv/bin/python -m pytest -q tests/test_ac_car_probe.py` | **61 passed** in 5.4 s |
| same, default venv (stock `ocd_lap`, replica unavailable) | **58 passed, 3 skipped** in 3.0 s (the 3 replica tests skip with the reason) |
| neighbours (`test_ac_calibration`, `_telemetry`, `_driving`, `_management`, `_preflight`, `test_provenance`, `test_acknob_space`) | 154 passed, 16 skipped, unchanged |

Covered: fits on synthetic traces (constant decel, torque recovery at 3900 / 7800 / 15600 and between candidates, two pedals, no replica, ABS heuristic, power variant choice, full-throttle segment, time to speed); straight finder (stadium and the real Barcelona track: 878 m); run phases, short straight, off-track drift, tyres out, overspeed; link validation (regression, duplicate, gap, bad packet, silence) and release on exit; command format; end to end `execute` on the fake game (brake + power, two pedals, refusals, off-track abort, telemetry loss, Ctrl+C, user stop, existing output, ABS-like slip, `--analyze` round trip); plan mode with `socket` patched to fail; the launcher's flags vs the parser; with the replica, **two self-consistency tests where the measurement is generated by the replica itself** (the fit returns 7800 N m, the power fit returns the generating turbo variant) and a full `execute` with the replica.

## 7. Unsure / for you

- **Never run in the real game.** The fake reproduces the protocol, not AC. First live run: use `-Plan`, then one brake run; read `_summary.txt`.
- **Brake torque may not separate on a grip-limited full brake** (replica front slip ratio 0.69 at 7800 and 1.0 at 15600: both near the tyre limit at speed). The result carries a `discriminates` flag; a pedal 0.4 run (`--set brake_pedals=1.0,0.4`, about 1.2 g vs 2.5 g at x2 / x4) is below grip and tells the torque directly. I left the default at the brief's full brake; I recommend running both.
- `ctrl_turbo0` as the boost target is my reading (AC_CAR_check §1.4), unverified; the gear index is taken as `gear + 1` (first gear = 1), the game's own table index is not resolved.
- Teleport height: from the car's current position + 0.3 m (PLACEHOLDER) for the first run, then the height measured on the straight. If the car is far from the straight the probe refuses and asks for `-HeightM`.
- Straight finder thresholds (curvature 5e-4 1/m, 30 m smoothing, 600 m minimum) are PLACEHOLDERS; on Barcelona it picks station 4583 m, 878 m (starts just before the line, curvature up to 4e-4 at its ends).
- AC's window must stay uncovered while the terminal asks for Enter (the plugin only drives vJoy when the window counts as active; `INACTIVE_ONLY_WHEN_COVERED=1` is set by `install_ac_plugin.ps1`); the launcher cannot enforce it.
- The PowerShell launcher could not be executed here (no PowerShell on the Mac); it is checked statically (flags, paths, brackets) and follows `ac_calibrate_f1r5.ps1`.
- The replica comparison needs `ocd_first_lap` on `sf70h-f1` and Jad's `accar` on the PC; without them the probe records and `--analyze` finishes on the Mac.
