# C3 compliance against ocd_first_lap (sim-runner, 22 Nov 2026)

Scope: stage C3 (setup critic trials), worktree branch `critic-c3` at `d6f8fe4`. Data build checked:
`runs/critic_c3/data/20261122_141106Z` (21,867 rows, data hash `69d3b175…`). Read-only: no source file in this repo,
in ocd_first_lap or in its `ocd_first_lap-f1` worktree was edited. All numbers below were measured with
`OMP_NUM_THREADS=2 .venv/bin/python <check script>`; the check scripts were throwaway and are not committed.
Car for the OCD checks: `sf70h_f1` from the ocd_first_lap worktree on branch `sf70h-f1` (`ee86683`, clean), put on
the path with `PYTHONPATH=<ocd_first_lap-f1>`, because `CarConfig` takes its constants from that car. Repeated on the
default path (ocd_first_lap `3945634`, car `sf70h_tum`, and `av21` for contrast).

**Verdict: PASS on the interface, units, signs, bounds and round trip. Five ISSUES/notes for the lead (section 8).**

## 0. Dependency state
- `git status --short` in ocd_first_lap: clean before and after (HEAD `3945634`). Same for the `ocd_first_lap-f1`
  worktree (HEAD `ee86683`).
- `ocd_lap.provenance` code_version now = `70c48ed08c49`, identical to the value recorded in the data build and in
  every C3 run config. Binary, sources and patches have not changed since the build.
- How C3 reaches ocd_first_lap: `ocd_lap.car_setup.KNOB` (bounds, `rlsetup/critic/knobs.py:9`),
  `ocd_lap.track.closed_path` (`rlsetup/critic/track_features.py:9`) and the module constant `ocd_lap.track.ROOT`, used
  only to read the vendored racetrack-database (`rlsetup/critic/geometry.py:39-40`). No monkeypatching, no `setattr`
  on ocd_lap and no writes. No C3 script instantiates `OCDBackend`. `closed_path` and `ROOT` are not on the
  project list of public ocd_first_lap pieces, but both are used read-only (minor, see 8.5).

## 1. Knob units and bounds
- `dataset.npz['knob_order']` == `KNOB_ORDER` (15 names). Every name exists in `ocd_lap.car_setup.KNOB`.
  `knob_bounds()` equals `KNOB[k].low/high` exactly.
- Units are the OCD knob units: Hz, N m/rad, -, m, m, -, -, -, deg, deg, deg, deg, -, -.
- `p == normalise(knobs)` exactly (max diff 0.0). An independent normalisation built from `KNOB` also gives 0.0.
  The round trip `denormalise(p)` vs knobs gives 1.2e-10 (float rounding on K_phi).
- All 21,867 rows are finite. **Rows with any |p| > 1 in the build: F1 2020 0/1192, F1 23 0/272, F1 24 0/205,
  F1 25 0/12184, F1 26 0/8014.**
- Before the drop (the `summary.json` box report, policy `drop`, stop rule waived for F1 2020 only), rows outside
  the OCD box were: F1 2020 1229/2475 (49.7 %; chi 1227, K_phi 2), F1 23 0/279, F1 24 1/206 (chi), F1 25 39/12461
  (chi), F1 26 204/8495 (chi 203, K_phi 1). An independent recount from the raw files agrees in size: team file
  1280/2565, F1 2020 telemetry export 149/256, F1 23 0/294, F1 24 1/214.
- Per-game physical ranges in the build all sit inside the OCD box. Examples: F1 2020 rake 0.023–0.033 m, F1 24 toe
  front 0–0.5°, F1 24 rear camber −2.2..−1.2°. Full table in the check output, available on request.

### Older-game adapters: hand spot-check (15 rows)
The rows come from the raw files the build reads (F1 2020 team file, F1 2020/23/24 telemetry exports). For each
row I recomputed the knobs independently from the research note (menu ranges in
`docs/research/f1_2020_23_24_setup_units.md` section 4, transcribed by hand), decision 8 (same fraction of the
menu → F1 25 click), and the R1 constants with the sf70h_f1 corner masses (151.147 / 185.353 kg, t = 1.6 m). I
compared them with `all_games_to_knobs` and then looked each row up in the build by `setup_hash`.

| Game | Rows | max \|hand − adapter\| | Found in build with equal knobs | Not in build (reason) |
|---|---|---|---|---|
| F1 2020 (3 team file + 2 export) | 5 | 0.0 | 1 | 4: outside box (chi 0.15–0.28 < 0.35) |
| F1 23 | 5 | 0.0 | 5 | – |
| F1 24 | 5 | 0.0 | 4 | 1: track `mexico` (dropped track) |

Example (F1 23, Spain): raw wing 46/40, susp 41/11, ARB 10/5, RH 33/37, diff 55/52, camber −2.5/−1, toe 0/0.1,
bias 55 → f 5.0/3.125 Hz, K_phi 4.649e5, chi 0.674, h_F 23 mm, rake 29 mm, aero 0.86, share 0.484, bias 0.55, toe
0/−0.10, lock 0.10/0.04.

Consistency with the research note:
- Menu ranges in `c3_config.GAME_MENUS` match section 4 for every click knob. The raw data lies inside them:
  F1 2020 1–11, F1 23 RH 30–42, F1 24 RH F 12–32 / R 45–83.
- Diff: F1 2020 and F1 23 use (pct − 50)/50; F1 24 and later use pct/100. This matches the note and the developer
  statement it quotes.
- Camber, toe and brake bias are passed through in degrees and as a front share, as the note says (degrees in every
  game, bias as % to the front).

## 2. Sign conventions
- Camber: the raw values are negative in every game and file (F1 2020 −3.5..−2.5 / −2..−1, F1 23 −3.3..−2.5 /
  −2..−1, F1 24 −3.5..−2.8 / −2.2..−1.2). They are passed through, which matches OCD's "negative = top inward"
  (`car_setup.py` notes). The translator writes `camber_out_rad = radians(camber_deg)`; the round trip (section 4)
  confirmed the applied value equals the request exactly.
- Toe: the raw values are ≥ 0 in every game. Front → +toe (toe-out), rear → −toe (game label "toe-in"). OCD convention
  is "positive = toe-out". This holds for all five games, and no adapter differs. The F1 2020 labels themselves are
  UNVERIFIED (research note 5.5), so this is the decision-8 assumption, not a measurement.
- Brake bias: pct/100 = front share. `OCDBackend.wheel_brake_torques` splits β front / (1 − β) rear. The round trip
  confirmed `backend.brake_bias_front` == the knob.
- Diff: drive = on-throttle, coast = off-throttle. Range [0, 1], with 0 = open (OCD `LSD_lock_*` default 0). The
  round trip confirmed the applied `drivetrain.LSD_lock_drive/coast` == the knob. **No adapter has a different
  sign.** See 8.2 and 8.3 for two semantic notes on the diff.

## 3. Feasibility (K_b ≥ 0)
- `knob_feasibility` / `bar_roll_rates` vs `ocd_lap.translator.suspension_rates` (the translator's
  `K_b = χK_φ − ½K_w t²`), on 2000 uniform points in the box: max |ΔK_b| = 0.0 N m/rad for sf70h_f1 and sf70h_tum,
  5.8e-11 for av21 (with the av21 constants passed in). Sign agreement 100 %.
- `CarConfig` (151.1467 / 185.3533 kg, 1.6 / 1.6 m) equals `CarGeometry.from_params(OCDBackend(car='sf70h_f1'))`
  exactly. `tests/test_c2_knobs.py` passes with the f1 worktree on the path (10 passed).
- **Share of data rows with K_b < 0 (translator, sf70h_f1): 0 % in every game** (F1 2020 0/1192, F1 23 0/272,
  F1 24 0/205, F1 25 0/12184, F1 26 0/8014). Minimum K_b = 10,000 N m/rad = the bar base of the R1 map, as built:
  `roll_from_bars` inverts the bar rates, so K_b ≥ 0 by construction. No pre-drop row has K_b < 0 either.
- For contrast only: with the av21 car (heavier corners, 1.5 m rear track) the same rows would give K_b < 0 in
  F1 23 9.2 %, F1 24 1.5 %, F1 25 19.3 % and F1 26 27.5 %. The critic's feasibility is valid only for the
  sf70h_f1 / sf70h_tum geometry (8.4).
- Uniform box: 50 % of points have K_b < 0. Support box: 56.2 % of its 2^15 corners have K_b < 0.

## 4. Round trip into OCD (20 setups)
Set: 5 per-game knob medians; 10 support-box corners (all-low, all-high, 8 random), with the 4 infeasible ones
projected to K_b ≥ 0 (keep χ and raise K_φ to the smallest feasible value, else χ → spring share); 5 random data
rows. Each setup: `denormalise` → `Setup(**15 knobs)` (other 11 knobs at their defaults) → `translate` →
`OCDBackend(powertrain='engine', car='sf70h_f1').reset(setup, StartPose(0, 0, 0, 30 m/s))` → 50 × `step(Inputs(0.02 rad,
throttle 0.3, brake 0), 10)` = 1 s at DT = 0.002 s, 10 physics steps per 50 Hz tick.
- **`Setup()` rejected none of the 20. Translator clamps: 0** (no negative bar rate). The applied ARB rate
  `2K_b/t²`, camber, toe, both LSD locks and the brake bias equal the request (max diff 0.0). All final states are
  finite; after 1 s the speed is 34.5–35.4 m/s and x is 32.1–32.6 m.
- **One translator warning: support-box corner 9** gives `rear lift coefficient 5.11 reaches OCD clamp 5.0 within
  2 cm of static ride height`, which means the rear downforce is clipped by OCD. Over all support-box corners,
  2048/32768 (6.2 %) trigger it, exactly those with aero_level 1.0, front share 0.355, h_F 0.020 m and rake 0.005 m.
  No data row triggers it (0 in all games). See 8.1.
- Same result on the default path (ocd_first_lap `3945634`, car sf70h_tum): 20/20 accepted, the same single
  lift-clamp warning.
- Speed (measured on this run, 2 threads): about 5 ms wall per 500 physics steps (≈ 10 µs/step), sf70h_f1, engine
  powertrain.

## 5. Track geometry (`data/tracks_extra`, 20 files)
**`ocd_lap.track.Track` cannot load these files through its public constructor.** `Track(name)` only reads
`<ocd_first_lap>/vendor/racetrack-database/{tracks,racelines}/<name>.csv` and needs a raceline, and the extra
files have none. It also writes a safe-line cache under `results_root`. Loading them as-is would mean copying files
into ocd_first_lap or patching `ROOT`, and both are forbidden. I therefore ran the same steps as `Track.__init__`
(`closed_path`, TUM heading normals, edge polygon + `is_valid`, `opt_min_curv` safe line with ocd_lap's `PLANNING`)
on each file, writing nothing. C3 itself does not feed these files to OCD; it reads them with
`rlsetup/critic/geometry.py`.
- Closed loop: yes for every file. The last point is not repeated, and the closing segment is 5.00 m, equal to the
  spacing. The json `closing_gap_m` of 0 refers to the source. Spacing 4.78–5.00 m. The csv sha256 matches the json
  for all 20.
- Length: polyline length vs json `length_m` differs by −0.01 % to −0.04 % for all 20 (the json value is 0.4–1.4 m
  longer, spline vs polyline). Against the official lengths where given: Catalunya_pre2023 +0.53 %,
  Melbourne_pre2022 +0.01 %, PaulRicard −0.37 %, Singapore_pre2023 +0.87 %, Sochi_bacinger +0.74 %,
  YasMarina_pre2021 +0.34 %.
- Width: 5.823 m each side on every file, the PLACEHOLDER constant (`width_assumed: true`).
- Edge convention: the critic's edges (left normal) equal Track's TUM-heading edges to 2e-13 m on all 19 valid files,
  so w_tr_right is on the right as in TUM.
- Polygon / safe line: valid with an inside safe line for 19/20. **Baku fails**: its centre line self-intersects
  (`LinearRing.is_simple` False). The run s ≈ 2200–2500 m comes within 0.95 m of s ≈ 4700–5100 m, so with the 5.8 m
  placeholder half-width the left edge crosses itself and `Track` would raise `invalid track boundary polygon`. Baku
  is not an older layout (F1 25/26 `azerbaijan`). See 8.6.
- Monaco: max safe-line curvature 0.147 1/m (R ≈ 6.8 m) against a 5.8 m half-width. The polygon is still valid.

## 6. QA gate (ocd_first_lap)
**Skipped.** `scripts/qa_gate.sh` needs write access. It rebuilds `ocd_native` in place in the ocd_first_lap root
(`scripts/build.sh`), and that binary is loaded by every process using the default path, including the running
distributed AC server. It also writes `results/Shanghai/` and `build/`, and `git write-tree` into the vendor object
store. I ran these read-only equivalents instead:
- vendor `Open-Car-Dynamics` is on branch `ocd-first-lap`, porcelain status clean, pin `94f8fb1` → HEAD `817242e`,
  pin..HEAD = 2 commits = 2 patches;
- ocd_first_lap tracked tree is clean;
- code_version `70c48ed08c49` is unchanged since the C3 build.

Since nothing in ocd_first_lap changed, the last green gate still applies. Run the gate when no process is using
the binary.

## 7. Provenance
- Data build `summary.json`: ocd_first_lap `3945634` clean, code_version `70c48ed08c49`, car-constant worktree
  `ee86683` clean plus a values hash, input file sha256s, style-rl commit, full `config`/`c3_config`/`map_config`.
  **This repo is `11ad955` dirty=True** (only a diff sha256 is stored, not the diff).
- Run configs: REF, T1, T2 and td3 record `d6f8fe4` clean, ocd_first_lap `3945634` clean, code_version
  `70c48ed08c49` and data hash `69d3b175…`. **T0 and T3 record `11ad955` dirty=True.**
- `runs/critic_c3/sweep_20261122_142612Z/config.json` stores argv, data hash, build sha256 and a code digest, but no
  git commit and no ocd_first_lap hash / code_version (`scripts/critic_c3_sweep.py:255-257`).

## 8. Issues and notes for the lead
1. **Lift clamp inside the support box.** 6.2 % of the support-box corners (aero_level 1, front share ≈ 0.355,
   h_F 20 mm, rake 5 mm) reach OCD's lift clamp of 5.0. OCD then clips the rear downforce without failing; the only
   signal is a translator warning. No data row is affected. A TD3 actor that pushes to that corner would get less
   downforce than the critic assumes. Fix (proposal, Ibrahim's call): add `ocd_lap.translator.lift_warnings(setup)`
   (public, side-effect free) to the actor's feasibility mask next to `knob_feasibility`, or shrink the support box
   on that corner.
2. **`lsd_lock_coast` has no effect in OCD.** Measured: lock_coast 0 vs 1 gives a max state difference of 0.0 over
   2 s (steer 0.05 rad, brake 0.2, and also with no pedals). lock_drive 0 vs 1 at full throttle changes the state
   strongly. Cause: `drivetrain_rwd_lsd_eqns.cpp` multiplies the coast ratio by the transmission torque, which is
   ≤ 0 in coast, and there is no engine braking, so only the preload acts (preload is 0, not a C3 knob). This is the
   known "diff coast lock no effect" item. The critic learns a coast-lock effect from game data that OCD cannot
   reproduce. It is not a code bug; the lead should decide whether to drop the knob from OCD queries or keep it as
   game-only.
3. **Diff "open" maps to different OCD values per game.** F1 2020 and F1 23 open (50 %) → 0. F1 24/25/26 "Unlocked"
   (menu minimum 10 %) → 0.10 (pct/100, C2 R1). This is consistent with the code and docstring, but it is a
   decision-8 / R1 choice the research note does not settle. Ibrahim's call.
4. **Car dependence.** `knob_feasibility` uses the sf70h_f1 constants, which sf70h_tum shares. On the av21 car
   9–28 % of F1 23/25/26 rows would clamp. Any OCD query must use `car='sf70h_f1'` (or sf70h_tum) for the critic's
   feasibility to hold. The venv's default path imports ocd_first_lap on branch `sf70h-tum-car`, which has no
   sf70h_f1; that car needs the f1 worktree on PYTHONPATH.
5. **Minor interface and provenance gaps.** `rlsetup/critic/geometry.py:39-40` reads `ocd_lap.track.ROOT` and
   `track_features.py:9` imports `closed_path`, both read-only and outside the project list of public pieces. Fix: accept,
   or set `GeometryConfig.tum_dir` explicitly. Data build, T0 and T3 were made from a dirty tree (`11ad955`); rebuild
   from a commit before quoting final numbers. The sweep config lacks the git / ocd_first_lap provenance; fix by
   adding `run_provenance()` to the config dict at `scripts/critic_c3_sweep.py:255`.
6. **Baku geometry is not usable as an OCD track.** The centre line self-intersects (min 0.95 m between
   s ≈ 2400 m and s ≈ 4900 m), and with the placeholder width the edge polygon is invalid. It is only used for style
   and z on F1 25/26 laps; check its corner / straight features before relying on them.

Observation, not a compliance issue: under decision 8 the F1 2020 rows are dropped selectively (49.7 %, all for
chi < 0.35), so the kept F1 2020 set is biased toward front-stiff roll balance. In the same way, F1 24 ride heights
(about mm per the developer, search extract) are compressed: rear 40–100 → 40–60 clicks, so 83 → 59 mm including the
5 mm offset.
