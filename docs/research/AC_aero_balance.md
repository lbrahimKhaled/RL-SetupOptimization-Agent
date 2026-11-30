# AC aero balance: why the replica's downforce split and rake differ from the game (2026-11-30)

Provenance: RL repo 6edd0ce (`data/ac/replica_f1modell_v2.json` untracked, sha256 2e75e2bd9c58fd38); ocd_first_lap-f1 ee86683, ocd_first_lap 3945634, both clean; accar b51f7b4. Probe files `runs/windows/ac/car_probe_20261129_211300` (wing 24), `_210757` (wing 30), `_194239` (statics); wing probes at 242 km/h, front wing 24/30, rear 16.

## 1. How the replica gets downforce and ride height
- OCD `RideHeightAerodynamicsModel`: rh_f = static_f + z - l_f*pitch, rh_r = static_r + z + l_r*pitch; per-axle lift = cubic in (rh_f, rh_r), clamped [0,5]; A = 1 m2, rho = 1.2; drag and lift at the CoG plus an axle-lift pitch torque.
- Cubics from accar `AcAero.fit_ocd` (AC wing law at 200 km/h), rule R4 `rlsetup/ac/aero.py:74`: box front [0, h_f+5 mm], rear [h_r-50, h_r+5], per setup.
- Static heights `translate.py:112`: h = ref + rho*(rod - rod_ref)*1e-4, ref 45/90 mm, rod_ref 250/0, rho 1.0 (`data.py:42`). 45/90 mm is an accar default (`car_geometry(static_ride=(0.045, 0.090))`, accar/aero.py:71); no AC file gives a ride height (only ROD_LENGTH 0.025/0.0, BASEY).
- OCD's body is level at rest (heave 0, pitch 0, rh 45/90): the 45 mm rake is only the aero lookup reference.

## 2. What AC's files and the game imply
- AC wing law: every wing sees AoA = body pitch and height h_cg + y cos(th) - z sin(th); moment balance puts front-wing lift 1.21x on the front axle, diffuser WING_4 0.48x, rear wings about -0.02..-0.05x. The split follows from (h_cg, pitch).
- Game at rest: pitch -0.281 deg, rake 17.6-17.8 mm (replica 45), CG 0.2619 m (0.2625), front weight 0.459 (0.4559), mass 764 kg (769.25); heights 59.2/77.0 mm with the replica's attitude convention.
- Game at 242.5 km/h: CG 0.2412 m, pitch -0.091 deg (rake 5.7 mm), heights 45.1/50.8 mm. Replica at 242 km/h: heave -24.3 mm, pitch +0.151 deg, rh 15.6/70.0 mm (rake 54.4).
- Load deltas (speed - static), game vs replica: front 5227 vs 5863 N (x0.892), rear 5567 vs 4678 N (x1.190), total 10795 vs 10541 N (x1.024); front share 48.4% vs 55.6%. Wing 30: 5107/5636 vs 5818/4666.

## 3. Causes
- A. Rake (dominant). AcAero at 242.5 km/h, wing 24/16, front/rear lift: replica attitude 5984/4387 N (57.7%), game attitude 5687/4848 N (54.0%). CG level alone ~15 N; rake is the whole effect. Rake gap at speed 48.7 mm = 27.1 static + 21.6 dynamic.
- B. R4 cubic fit vs AC law at the replica's heights: front +213 N (+3.6%), rear -10 N.
- C. Drag moment: AC (drag at wing heights) shifts 492 N rearward; replica (drag at CoG) ~290-300 N. Consistent with data, not verified from AC source.
- D. Closure: AC law at game attitude minus the drag shift gives 5195/5340 N vs measured 5227/5567 N; residual +32/+227 N (+2.5%), possibly air density 1.225 (hypothesis).
- Share 55.6% -> 48.4% (-7.2 pp): rake -3.7, fit -0.8, drag moment -1.8, residual -0.9.
- E. Rod ratios 0.968/1.025: no effect for `bcn_f1_best_ac` (default rods); <= 0.8 mm over the rod box.

## 4. Replica held at 242 km/h, wing 24 (refs changed in memory only)
| refs F/R mm | rh at speed F/R | front N | rear N | share |
|---|---|---|---|---|
| game (measured) | 45.1/50.8 | 5227 | 5567 | 48.4% |
| 45/90 (as is) | 15.6/70.0 | 5863 | 4678 | 55.6% |
| 59.2/77.0 (game static) | 30.6/55.5 | 5683 | 4983 | 53.3% |
| 74.5/70.8 (attitude matched at speed) | 47.1/48.2 | 5444 | 5226 | 51.0% |

## 5. QSS lap, `bcn_f1_best_ac`, Catalunya Track.path (`rlsetup.ac.qss.lap_time`)
| variant | lap s | change |
|---|---|---|
| replica as is | 87.514 | - |
| refs = game static 59.2/77.0 | 87.436 | -0.078 |
| refs = 74.5/70.8 | 87.420 | -0.094 |
| lift x0.8915 front, x1.1901 rear | 88.008 | +0.494 (upper bound, contains artefact C) |
| front only / rear only | 88.135 / 86.886 | +0.621 / -0.628 |

Net: <= 0.1 s from heights, <= 0.5 s (0.6%) from the split, QSS only; closed-loop laps and the optimal setup not re-run.

## 6. Fix options (Ibrahim decides)
- F1. Ride-height refs = measured static 59.2/77.0 mm (`scripts/ac_build_replica_v2.py`, rebuild): share 53.3%, QSS -0.08 s.
- F2. Refs matched to the game's attitude at ~240 km/h (74.5/70.8): share 51.0%, but static rake -3.7 mm (low-speed heights wrong).
- F3. Refit R4 around the real operating attitude at speed (removes the +3.6% front fit error).
- F4. Like-for-like probe: remove the drag-moment shift from both sides; add a second hold speed (~150 km/h).
- F5. Only after F4: per-axle lift gains (~x0.90 front, x1.19 rear).
- F6. Accept the gap (<= 0.6% of the lap in QSS); probe wing 14-17 front and the rear wing in game, since `bcn_f1_best_ac` runs 17/13.

## 7. Notes
- The AC car needs `PYTHONPATH=<repo>:/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1`; the venv's .pth checkout lacks the AC CarSpec fields.
- `replica_f1modell_v2.json` is untracked and its provenance block records turbo 'ac' / gate 90 (current defaults ctrl_turbo0 / 85; aero keys unaffected).
