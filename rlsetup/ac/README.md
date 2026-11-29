# rlsetup/ac: the Assetto Corsa SF70H and its 15 setup knobs

Spec: `docs/specs/AC_CAR_knobs.md` (incl. Ibrahim's decisions O1-O6, 28 Nov). Units and open in-game checks: `docs/research/AC_setup_units.md`. Report: `docs/handoff/AC_CAR_knobs_coder.md`.

| Module | Role |
|---|---|
| `knobs.py` | `ACSetup`: 15 knobs in AC item units (slots 13-14 = heave springs HF / HR, O2 revised), normalised vector, snapping to the slider grid, `to_ac_ui()`, `saved_values()` (setup-file VALUEs) |
| `setup_file.py` | `read_setup_ini(path)` -> snapped `ACSetup` of a setup file saved by the game; strict on the 15 knobs (inside setup.ini MIN..MAX, on the grid, left = right, else `SetupFileError`), other sections reported (`read_setup_report`); named setup `bcn_f1_best_ac` |
| `translate.py` | `ac_overrides(setup)` -> the 40 OCD keys the knobs own (incl. the two heave springs and the packer gaps); the other 181 replica keys are fixed (dampers, LSD locks, ...); shim `Setup` |
| `aero.py` | AC wing model fitted to OCD's lift polynomial, rule R4 |
| `car.py` | `register()` (car 'ac_sf70h' in `ocd_lap.cars.CARS`), `AcSetupBackend` (wraps Jad's glue, restores the powertrain patch), ground-contact gate, provenance |
| `qss.py` | g-g-v and QSS lap with the AC overrides and engine limit |
| `env.py` | `ac_env_config()`: EnvConfig with the brake-torque parameter |
| `data.py` | `AcCarConfig`: parameters and calibration constants, each with status (TODO = in-game check or web question) |
| `sources.py` | where accar (pinned b51f7b4) and F1MODELL live; verification |

Run: `PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1 .venv/bin/python -m pytest -q tests/test_acknob_*.py` (add `-m slow` for T9 / T10).
accar is found on `sys.path`, `RLSETUP_ACCAR_DIR`, or the default worktree path in `sources.py`; a `.pth` in the venv pointing at `ocd_first_lap-ac/ac_sf70h_car` also works.
Parameters can be overridden per process through `RLSETUP_AC_CONFIG='{"brake_torque_total_Nm": 15600}'` (reaches spawn / forkserver workers).
