# A3 S2: sanity check of the best setups (Barcelona, R6b, K* = 10k)

Spec: `docs/specs/A3_single_track_final.md` §4. Report only; bounds unchanged (Q6).
Run: `scripts/a3_s2.py run ablation check` → `runs/a2_pilot/a3_s2` (manifests `lists/ablation.json` list
cc975ece68724788, `lists/check.json` 241f4108bb474467). Full numbers: `runs/a2_pilot/a3_s2/analysis/s2_report.json`
(`scripts/a3_s2.py report`). Labels = 7-clean-in-30 stochastic mean at 10k [s]; seeds 12–14 for every row.

## Knobs at or near a bound (p distance to ±1 < 0.25)
| setup | QSS [s] | on the bound | near (p distance) |
|---|---|---|---|
| native | 84.738 | camber F/R 0 (upper), lsd_lock_drive 1, lsd_lock_coast 0 | – |
| lookup02 | 83.225 | lsd_lock_drive 1 | ride_freq_rear 0.09, roll share 0.12, front height 0.13 |
| pert4 | 83.331 | **front ride height 20 mm**, lsd_lock_drive 1 | roll share 0.09, rear freq 0.11, camber F 0.21, rake 0.24 |
| direction_1p40 | 83.460 | **front ride height 20 mm**, lsd_lock_drive 1 | roll share 0.07, rear freq 0.12, rake 0.17, camber F 0.20 |
| residual_actor | 83.596 | **front ride height 20 mm**, lsd_lock_drive 1 | roll share 0.07, rear freq 0.12, camber F 0.20 |

All five are feasible. The applied OCD changes vs native (`setup_map.applied_diff`) are 30–32 parameters per setup.
They cover aero map coefficients and c_d (through aero level), static ride heights and CoG height, springs, ARB, the
dampers (which follow the ride frequencies), camber/toe per wheel, LSD coast lock, and the wrapper brake bias.

## QSS attribution by knob group [s], range = "add to from" / "remove from to"
| group | native→pert4 (−1.407) | lookup02→pert4 (+0.106) | native→residual (−1.142) | lookup02→residual (+0.371) |
|---|---|---|---|---|
| camber | −0.94 … −0.83 | −0.02 | −0.92 … −0.83 | −0.03 … −0.02 |
| ride height + rake | −0.73 … −0.44 | −0.09 … −0.07 | −0.72 … −0.55 | −0.09 … −0.08 |
| front height alone | −0.41 … −0.35 | −0.10 … −0.09 | −0.41 … −0.35 | −0.10 … −0.09 |
| aero level/share | −0.08 … +0.17 | +0.23 … +0.33 | +0.24 … +0.43 | +0.51 … +0.61 |
| brake bias | −0.14 … +0.10 | −0.05 | −0.13 … +0.11 | −0.11 … −0.05 |
| springs/ARB | −0.02 | −0.01 | −0.02 | −0.02 … −0.01 |
| toe | +0.04 … +0.08 | +0.01 … +0.02 | +0.03 … +0.08 | +0.02 |
| diff | 0.00 | 0.00 | 0.00 | 0.00 |

These reproduce the §1 rows (native 84.738, pert4 83.331, lookup02 83.225).

## Driven ablation of pert4 (9 jobs) and references (S1 10k labels, same seeds)
| setup | labels s12 / s13 / s14 | mean | clean | vs pert4, paired mean [95 % t] | vs lookup02 |
|---|---|---|---|---|---|
| pert4 | 86.423 / 86.506 / 86.527 | 86.485 | – | – | −0.266 |
| (a) camber at native 0/0 | 87.113 / 86.605 / 86.890 | 86.870 | 7/8, 7/7, 7/7 | **+0.384** [−0.351, +1.119] | +0.119 |
| (b) front height 35 mm, rake 50 mm | 86.750 / 86.756 / 86.767 | 86.758 | 7/7 ×3 | **+0.272** [+0.154, +0.391] | +0.007 |
| (c) aero level 0.64, brake bias 0.52 | 86.417 / 86.650 / 86.591 | 86.553 | 7/7, 7/11, 7/8 | +0.067 [−0.120, +0.254] | −0.198 |
| lookup02 | 86.714 / 86.632 / 86.907 | 86.751 | – | +0.266 | – |
| native | 87.115 / 86.752 / 87.009 | 86.959 | – | +0.474 | +0.208 |

Reading (3 seeds; label noise ≈ 0.18 s):
- Both model-artefact groups each take back about all of pert4's 0.27 s advantage over lookup02. Removing pert4's
  camber costs +0.38 s on average, but s13 is much smaller (+0.10) and the interval spans 0. Removing its low front
  ride height and rake costs +0.27 s, consistently over the three seeds. The two parts overlap, so they do not add up.
- The driver-familiarity part (c) is small: lookup02's aero level and brake bias on pert4 cost +0.07 s (interval
  spans 0), and the clean rate drops to 7/11 on s13. In QSS, (c) is the fastest of all setups (82.855 s), so here
  QSS and the driven label disagree by about 0.5 s in rank.
- Check: a job fine-tuned for exactly 10k steps (pert4, s12) gives 86.423275430608 s, bit-identical to the S1 10k
  snapshot of the 20k run. So S3/S4 jobs at K* = 10k pair exactly with the S1 10k labels.

## What OCD does and does not model (Q6 caveat)
- Ride height: `ocd_lap/aero_map.py` is a PLACEHOLDER linear map (CzA +2 % per cm below the 35/85 mm reference;
  CoG height follows ride height). There is no drag cost, no floor/plank contact, and packers sit at a fixed gap.
  Lower is always better up to the bound, and three of the four best setups sit on the 20 mm bound.
- Camber: the gain is through MF5.2 camber thrust in lateral force (PVY3, PKY3, PDY3). There is no camber change in
  roll or travel, no longitudinal camber penalty, and no tyre temperature or wear.
- Coast lock (lsd_lock_coast) has no OCD effect (diff group 0.000 s in QSS). It is kept by the hard rule; its value
  is noise.
- Bounds unchanged. The A3 final picks get the same table and attribution when they exist.

Not done here: the spec §4 QSS-CMA-ES run (2,400 QSS laps). It needs `cma` (pycma 4.6.0), which is not installed in
`.venv`. Its code is in S3 (`rlsetup/a3/baselines.py`).
