# Assetto Corsa on this PC (game and learner on one machine)

Two stacks:
- **`rlsetup.assetto` (main):** the code that ran on the Lenovo (worker, bundle v11 from `ac-lenovo-tcp`, hashes in `data/ac/lenovo_v11_BUILD.json`) with the learner on the Mac. Here, both run on this PC over 127.0.0.1. SF70H (`ks_ferrari_sf70h`) on Barcelona GP (`ks_barcelona`, `layout_gp`). The source actor is an OCD SAC policy (sf70h_tum on Catalunya, 159 obs, 3 actions). Runs in `ocdenv`.
- **Upstream `assetto_corsa_gym` trainer (optional):** `train_ac.ps1` in `acenv`. It's only used as a cross-check. Its in-game plugin (`sensors_par`) is shared by both stacks.

## How it fits on one PC
```
acs.exe (High priority, 100 FPS cap)              ocdenv python
  apps/python/sensors_par (AC's Python 3.3)
    ego server    127.0.0.1:2345 <-- UDP 25 Hz -->  worker (ac_worker.ps1): actor inference, CPU, 1 thread
    management    127.0.0.1:2347 <-- TCP ------->     reset, static info
    drives vJoy itself, 100 Hz tick                     | chunks (NPZ) / new actor (zip), token-authenticated
                                                        v
                                                    learner (ac_server.ps1), 127.0.0.1:2350  [learn.py: Mac]
```
- `install_ac_plugin.ps1` patches the installed plugin. The servers bind `127.0.0.1` (upstream binds `0.0.0.0`). `vjoy_executed_by_server = True` at 100 Hz, which `rlsetup.assetto` requires (`SteeringMap.verify`: "server-side vJoy controls required"; `Parked`: 100 / 25 Hz).
- The worker raises `acs.exe` to High priority, so the learner's update bursts can't drop AC below its 100 Hz tick.
- The TCP token is local: `runs\windows\ac\tcp-session.key` is created on first use and git-ignored. The Lenovo's key belonged to the Mac pairing, so it isn't reused here.

## Walkthrough
State on 17 Nov 2026: AC is installed, CSP is installed, the SF70H and Barcelona are present, and the plugin is installed (step 3). `check_ac.py` shows what's left at any time:
`C:\Users\imk14\ocdenv\python.exe platforms\windows\ac\check_ac.py` (add `--live` while a session runs).

1. **vJoy (needs admin).** Run `Downloads\vJoySetup.exe` (vJoy 2.x) and accept the driver prompt. Then open **Configure vJoy**: device 1 must be enabled with axes **X, Y, Z** and at least **2 buttons** (the default device 1 has these). `Vjoy.ini` maps X = steering, Y = throttle, Z = brake, button 1 = gear up, button 2 = gear down.
2. **Custom Shaders Patch:** done. The plugin's car reset needs it.
   **64-bit AC without admin:** the plugin only works in 64-bit `acs.exe` (its `system\x64` libs; `launcher.ini` must have `X86=0`). 64-bit `acs.exe` needs the VC++ 2013 x64 runtime, which Steam can't install without admin (the admin prompt on every launch). Without it, AC quits in about 2 s with `0xC000007B`. Fix used here: `msvcp120.dll` and `msvcr120.dll` (x64, Microsoft-signed, extracted from Steam's `_CommonRedist\vcredist\2013\vcredist_x64.exe`) are in `%LOCALAPPDATA%\ac-vcruntime-x64`, and that folder is on the user PATH. Restart Steam and Content Manager after changing PATH. With admin, running that installer does the same thing.
3. **Plugin, socket libs, controller presets:** done by `install_ac_plugin.ps1`. It copied `sensors_par` into `assettocorsa\apps\python`, the socket DLLs and Lib into `system\x64`, and `Vjoy.ini` / `WASD.ini` into `Documents\Assetto Corsa\cfg\controllers\savedsetups`. On the Lenovo this was done by hand: dragging the files into Content Manager and the AC folders. To redo it, close AC and run it again.
   It also sets CSP `[CONTROL] INACTIVE_ONLY_WHEN_COVERED=1` in `Documents\Assetto Corsa\cfg\extension\general.ini`. Without it, AC ignores vJoy as soon as its window loses focus, so a screen lock froze the car on its last input on 18 Nov and the worker exited. The setting is read when AC starts. Whether it also holds while the PC is **locked** (the lock screen may count as covering AC) has not been tested yet.
4. **Content Manager settings:**
   - Settings > Assetto Corsa > Video: **framerate limit 100** (the plugin ticks at 100 Hz). Windowed or borderless makes it easier to keep the window focused.
   - Settings > Assetto Corsa > Apps (Python apps): enable **sensors_par**.
   - Settings > Assetto Corsa > Controls: **Load preset > Vjoy** (from `savedsetups`). The input should show "vJoy Device" for steer, throttle and brake.
   - Assists: automatic gearbox ON (the actor has no gear output), auto clutch ON, TC / ABS / stability OFF, damage OFF, fuel and tyre wear OFF, tyre blankets ON (upstream `INSTALL.md` §2.5).
5. **Start a session.** Drive > Hotlap, car **Ferrari SF70H**, track **Barcelona, layout GP**, then Go. In the game, open the right-hand app bar and turn on `sensors_par`. Then run `check_ac.py --live`: it should print `car=ks_ferrari_sf70h track=ks_barcelona`.
6. **Steering calibration for this PC** (about 10 s): car stationary, **N** visible, you at the keyboard. Run `powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_calibrate.ps1`, which writes `runs\windows\ac\steering.json`. The Lenovo map is kept in `data\ac\steering_sf70h_barcelona_lenovo.json` for comparison: about ±0.300 rad of road-wheel angle at full lock, reached by command ±0.5.
7. **Train** (two windows, AC in front):
   ```powershell
   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_server.ps1   # learner: Mac tcp-full-002 settings, runs\windows\ac\server-001
   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_worker.ps1   # driver:  runs\windows\ac\worker-001
   ```
   Learner settings (from `START_MAC_FULL.command`): `--batch-size 256 --buffer-size 300000 --warmup-transitions 5000 --critic-updates 1000 --transitions-per-update 4 --updates 0 --critic-init runs\mac\D2\bcn\seed0\checkpoints\best.zip --keep-learners 2 --max-no-update 20`. The first 5,000 transitions (about 200 s of driving) use the source actor unchanged; then 1,000 critic-only updates; then one update per 4 new transitions. Progress: `runs\windows\ac\server-001\progress.jsonl`.
   The worker settings are the Lenovo's (`START_LENOVO_FULL.cmd` v11): `ocd_path` reference (`data\ac\ocd_path_reference_barcelona.json`), 3750 steps / 180 s per drive, exploration 0.3, an evaluation drive every 10th, and 5 consecutive failures allowed. Ctrl+C stops it; run it again to continue.

## Car probe: brake torque, engine power and setup clicks of the SF70H (`ac_car_probe.ps1`)
Measures in the game what the AC replica (`rlsetup/ac`) still guesses, and writes the values to put into `AcCarConfig` (`rlsetup/ac/data.py`). It teleports the car to the start of the longest straight of the loaded track (the CSP `rl_teleport` app, as the training starts do) and drives two runs:
1. **Brake:** full throttle to about 300 km/h (less if the straight is short: the run begins to brake when the straight left equals the stop distance plus a margin), then full brake to about 100 km/h. Peak and mean deceleration (g) against speed, compared with the replica at `brake_torque_total_Nm` 3900 / 7800 / 15600 (same maneuver on our AC backend, same start speed) and a continuous scan; the best value comes with its rms error in g and a flag if the candidates are not told apart.
2. **Power:** full throttle from about 100 km/h through the automatic gears. Acceleration against speed, time to 150 / 200 / 250 / 300 km/h and the upshift speeds, compared with the replica in both turbo variants (Jad's boost law, 758 kW, which is `AcCarConfig.turbo = 'ac'`, and the `ctrl_turbo0.ini` target, about 531 kW). A fit to `ctrl_turbo0` has no parameter yet and is reported as "code change needed".
3. **Setup clicks** (camber / toe / rod / wing), `-Tests setup`: checks that the clicks of the game's setup screen give what `rlsetup/ac/translate.py` assumes (`docs/research/AC_setup_units.md`): static camber and toe per click, ride height per rod unit, front-wing downforce at speed. The probe writes 11 setup files (default, 2 camber, 2 toe, 4 rod, 2 wing) made from a **template the game saved** (every item as the game writes it; only the varied sections change, left = right). You load them one by one; the probe reads camber, toe, suspension travel, body pitch and CG height from the standing car and, for the default and the two wing files, holds 250 km/h for 5 s on the straight and reads the tyre loads. Every value of every file is checked against the MIN, MAX and STEP of `data/F1MODELL/setup.ini` before the first file is written (one violation writes nothing).

   **In the game, once:** Setup screen, reset to the default setup, Save it as `rlprobe_template`.
   **Then for each file** (the probe prints the name; the same steps every time): Garage > Setup > Load > that file > Drive; let the car stand still (pit lane or track); press Enter in the terminal.
   The three files that also drive (default, wing 24, wing 30) teleport the car onto the straight themselves; answer YES / GO once at the start and keep the AC window uncovered. Camber and toe change on both axles in one file, in opposite directions, so 11 loads are enough; `-ExtraArgs @('--setup-items','camber,toe,rod')` leaves the wing out (9 files, the car is never driven).
   ```powershell
   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 -Tests setup -Plan   # the files, their values and the steps above, nothing is written
   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 -Tests setup          # YES / GO, then one Enter per file
   ```
   The files go to `Documents\Assetto Corsa\setups\ks_ferrari_sf70h\<track>-<layout>` and `...\generic` (two folders, because the game's load list for a layout is not verified); only `rlprobe_*` files are ever replaced, delete them afterwards. `_summary.txt` then lists, per item, the value to set and the `AcCarConfig` parameter (`camber_zero_offset_deg`, `toe_deg_per_unit_front/rear`, `toe_sign_front/rear`, `rod_to_height_front/rear`, `wing_angle_offset_deg`) and every measured setup. Without a template (or if the game would not load a template-based file) answer `partial` at the prompt: the probe then writes our 15-knob text, **unverified to load**.
   **Not verified without the game (PLACEHOLDER):** that a loaded setup is applied once the car leaves the garage; that the telemetry is live with the car standing in the pit lane (speed below 0.05 m/s for 3 s with released pedals); that the `rlprobe_` files show in the Load list of the track folder or of `generic`; the straight is long enough for the 5 s hold at 250 km/h (Barcelona: the hold is cut short if it is not; the probe uses what it has); the camber / toe handedness of the wheel heading vectors (the probe flags a front toe that falls with the item as a flipped handedness).

Preconditions (the probe asks for the first two and checks the rest): ABS, TC and stability control OFF and the automatic gearbox ON (the plugin's packet has no aid flags, so you confirm; if a key such as `tc` or `abs` ever appears and is on, the probe refuses; after a full brake it also warns if no front wheel ever slipped beyond 0.2, which means an ABS was working); `ac_calibrate.ps1` done on this PC; the car stands on the straight or within 400 m of its start (the teleport needs the road height; `-HeightM` overrides); you at the keyboard (no server watchdog) with the AC window visible.
```powershell
powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 -Plan   # offline plan: straight, runs, guards. Nothing connects
powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1         # asks YES (aids off) and GO (at the controls), then one Enter per run
```
Every run is guarded like `calibration.py`: it aborts, brakes and releases the pedals on tyres off the track, more than 4 m off the line, a heading error, overspeed, a stall, a run over 60 s, or no telemetry for 0.5 s (a lost link leaves the throttle released and a moderate brake held, because the server would otherwise keep the last command). `Ctrl+C` does the same. Read-only phases send only `connect` / `disconnect`. Telemetry gaps, duplicates and counter regressions stop the run.

Output, never overwritten: `runs\windows\ac\car_probe_<stamp>.json` (full result with the sample traces), `_summary.txt` (for every item the value to set and the exact file and `AcCarConfig` parameter, the current value, the evidence and a confidence), `_trace.jsonl` (every packet). The replica comparison needs `ocd_first_lap` on the `sf70h-f1` branch and Jad's `accar` (`RLSETUP_ACCAR_DIR`); without them the PC records the measurements and the comparison is finished on the Mac with `PYTHONPATH=<ocd_first_lap-f1> python -m rlsetup.assetto.car_probe --analyze runs/windows/ac/car_probe_<stamp>.json`. Parameters of the probe (speeds, guards, the setup steps, a second, lighter brake run) are `ProbeConfig` in `rlsetup/assetto/car_probe/config.py`; set one with `-ExtraArgs`, because `powershell -File` splits a value with a comma: `& .\platforms\windows\ac\ac_car_probe.ps1 -ExtraArgs @('--set','brake_pedals=1.0,0.4')`. Tests: `tests/test_ac_car_probe.py` (fake AC, no game needed).

## Learner code (from the Mac branch `ac-barcelona-transfer`, 095d6d8)
`learn.py`, the newer `distributed.py` (adds `--critic-init`; worker side unchanged), the `tests/test_ac_*` suite, `scripts/ac_*` and `docs/AC_QUICKSTART.md` / `docs/handoff/AC_*.md` are taken from that branch as-is (the rest of the branch, slides and C2 work, is not merged). On this PC the 257 AC tests pass, and so does `scripts/ac_loopback_smoke.py` (real learner and worker processes against a simulated 25 Hz AC, with a random stand-in actor via `--actor-bundle`). The harness needed one Windows fix: ignore `ConnectionResetError` on UDP `recvfrom`, as the real plugin does.

## Model files from the Mac (copied to this PC on 17 Nov 2026)
Done: the manifest sha256 matches `e4cdf256…`, and `--critic-init` loads (alpha 0.063). For another PC, model files are git-ignored, so copy them over by hand (USB or cloud), keeping the paths:
1. `runs/ac/source_actor/` (`actor.pt`, `config.json`, `manifest.json`; manifest sha256 `e4cdf256…` in `data/ac/lenovo_v11_BUILD.json`).
2. `runs/mac/D2/bcn/seed0/checkpoints/best.zip` and `runs/mac/D2/bcn/seed0/config.json`. These are for `--critic-init`, which accepts only that exact checkpoint. With them, (1) can also be re-exported here: `python -m rlsetup.assetto.actor export --checkpoint ...best.zip --config ...config.json --output runs\ac\source_actor`.
3. `runs/ac/tcp-launch/START_MAC_FULL.command`, for the exact `--updates` and `--batch-size` (the rest of the schedule is in `ac_server.ps1`).
4. Optional, to continue the Mac run rather than start fresh: the Mac server work dir `runs/ac/tcp-full-002`.

On the Mac:
```bash
cd <repo> && zip -r ac_for_windows.zip runs/ac/source_actor runs/mac/D2/bcn/seed0/checkpoints/best.zip \
    runs/mac/D2/bcn/seed0/config.json runs/ac/tcp-launch/START_MAC_FULL.command
```
Unzip it into the repo root here.

## Upstream trainer (optional)
`setup_acenv.ps1` builds `acenv` (a clone of ocdenv plus `requirements-ac.txt`, numpy < 2.5 for numba's `cross2d`). `train_ac.ps1` runs upstream `train.py` with `ac_local.overrides`. Its car configs cover only `dallara_f317` (a mod), `bmw_z4_gt3` and `ks_mazda_miata`, not the SF70H. Output goes to `..\assetto_corsa_gym\outputs\<timestamp>\` (upstream crashes if `work_dir` is set).
