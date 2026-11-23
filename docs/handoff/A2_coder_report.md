# A2 pilot, round 1: coder report (live)

Branch `a2-pilot` (worktree `RL-SetupOptimization-Agent-a2`), not committed. Spec `docs/specs/A2_ocd_pilot.md` with the
binding amendments A1-A18 of `docs/specs/A2_review.md`. Results write-up: `docs/results/a2_pilot.md`.

## Code
- `rlsetup/a2/config.py` protocol constants (fine-tune, selection / reporting episodes, paths).
- `rlsetup/a2/critic_link.py` read-only import of `rlsetup.critic` from the actor-a1 worktree (appended to
  `rlsetup.__path__`; nothing copied). Commit recorded in every list / job provenance.
- `rlsetup/a2/setup_map.py` p -> R5 setup with the 15 knobs replaced (values within 1e-9 relative of R5 snap to
  R5's exact value), feasibility gate, applied-OCD-parameter diff.
- `rlsetup/a2/tables.py` per-setup QSS profile (same builder as R5's) and corner table with R5's 8 units and
  rebuilt speed fields (A6); cached in `runs/a2_pilot/cache/`, never in `data/`.
- `rlsetup/a2/job.py` one job: gate -> tables -> frozen-driver reporting episode (A11 extra) -> 20k fine-tune
  (snapshots 10k / 20k) -> selection episode (A5) + reporting episode per snapshot -> keep -> 10 stochastic laps.
- `rlsetup/a2/joblist.py` rule-based lists (C0-C4), job ids and list hashes (A12).
- `rlsetup/a2/analysis.py`, `scripts/a2_analyse.py` analysis (A9, A10, A15-A17).
- `scripts/a2_pilot.py` runner (lists, run pool, single job, status). Tests: `tests/test_a2_pilot.py`.

How to run: `PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:. .venv/bin/python scripts/a2_pilot.py ...`
(commands in the script docstring).

## C0 summary and A18 gate (23 Nov, 11:35 UTC)

13 jobs (A11 + a full-length repeat of R5 seed 0). Machine: the actor_a1 offline job (4 workers) ran throughout,
4 A2 processes. Job wall time 6-8 min; the 20k fine-tune takes 270-310 s (7442 gradient updates).

| setup | seeds | status per seed | J [s] per seed (5 flying laps if clean5) | stochastic clean |
|---|---|---|---|---|
| R5 frozen | - | partial (3 flying laps, off track at 3968 m) | 85.316 | 9/10 |
| R5 fine-tuned | 0-4 | undrivable, partial, partial, clean5, clean5 | -, 85.571, 85.928, 85.073, 85.234 | 10/10 each |
| aero 0.40 fine-tuned | 0-2 | clean5, undrivable, clean5 | 86.582, -, 86.521 | 6, 8, 7 /10 |
| aero 0.60 fine-tuned | 0-2 | clean5 x 3 | 85.561, 85.370, 85.612 | 8, 10, 10 /10 |

Gate (A18):
- A4: PASS. R5 seed 0 run twice at full length: identical J, laps, crash points, stochastic laps and fine-tune
  record (only wall times differ). The 6k-step smoke pair was identical too.
- aero 0.40 drivable under frozen alpha (A1): PASS. 2 of 3 seeds clean5 (86.52-86.58 s); seed 1 undrivable.
- Fine-tune worse than frozen by > 0.3 s: PASS. Mean J of the 4 drivable R5 seeds 85.452 s vs frozen 85.316 s
  (+0.14 s); clean5 seeds only 85.153 s (-0.16 s).
- sigma_seed > 0.3 s: PASS, barely. Pooled over the three setups, clean5 + partial J: 0.279 s with 6 dof (not 10:
  2 of 11 fine-tuned jobs have no flying lap). Per setup: R5 0.380 s (4 values), aero 0.40 0.043 s (2), aero 0.60
  0.127 s (3). Clean5 only: 0.109 s (4 dof). With 6 dof the 95% interval of the sd is about 0.18-0.61 s.

So no gate condition fires and C2-C4 were launched (11:35 UTC). Risks for the round:
- The deterministic episode is fragile: only 8 of the 22 reporting episodes of the 11 fine-tuned C0 jobs (two
  snapshots each) finish 6 laps; the crashes sit at the same three spots (3963-3968 m, 1691-1761 m, 3465 m), which R5 training also
  crashed at. The frozen R5 itself goes off in lap 5. The stochastic laps (slower by ~2 s) are 10/10 on R5.
- Only R5 seeds 3 and 4 are clean5, so the A10 paired comparison (clean5 on both sides) is defined only for jobs
  with seed 3 or 4. The analysis also gives an unpaired comparison against the clean5 control mean, marked as
  secondary.
- The paired-difference sd of A10 has 1 dof (only aero 0.60 seeds 1-2 pair with drivable controls), so the
  A10 fallback sqrt(2) sigma_seed = 0.394 s is used; "beats control" needs d < -0.79 s.
- The snapshot choice matters a lot: in 6 of 11 fine-tuned jobs exactly one of the two
  snapshots is clean in the reporting episode (e.g. R5 seed 4: 10k clean 85.23 s, 20k off at 1691 m). The
  selection episode (A5) picked the snapshot with the better reporting result in every job where they differ.

## Launch log (UTC, 23 Nov)
- 11:05 unit tests pass (14 in tests/test_a2_pilot.py).
- 11:09 smoke (6k-step fine-tune, `runs/a2_pilot/smoke/`): frozen R5 reporting episode reproduces the probe bit for
  bit (85.275 / 85.368 / 85.304 s, off at 3968 m in lap 5); R5 seed 0 and its repeat bit-identical (A4 smoke).
- 11:12 lists frozen: `lists/c0.json` (13 jobs, hash 1717f5d0...), `lists/round1_c234.json` (22 jobs: C2 10, C3 5,
  C4 7; hash ccf3cd37...). C1 waits for the A1 delivery (not in runs/actor_a1 yet).
- 11:12-11:35 C0, 4 processes (actor_a1 offline job alive).
- 11:35 C2-C4 launched, 4 processes, rising to 8 when actor_a1 has finished.
- 12:08 actor_a1 offline run finished; A1 delivery `deliver_20261123_120856Z` (arm top_a1_q1, 5 seeds, critic
  T0_E_critic1, actor worktree commit 659bc43 + uncommitted docs) appeared at 12:10.
- 12:12 `lists/round1_c1.json` frozen (18 jobs, hash 05581b8f...): styles median + person2 + person3 (largest
  s~ distance, 8.12, among the 7 Barcelona persons), plus a3_person4 (nearest to R5) and a2_person5, a3_person7
  (farthest). All 40 delivered projected proposals are feasible; the critic q1 recomputed here matches the
  delivery's q1 to 1e-3. C1 launched with 6 processes (C2-C4 finishing its last 2 jobs; total <= 8). The C1
  runner keeps its cap of 6 after C2-C4 ended (restarting it mid-run would duplicate running jobs).
- C1 ride heights (lead's request): every C1 setup has front ride height 20 mm (its KNOB lower bound) and rake
  12.3-18.9 mm, so OCD's applied static ride heights are front 20 mm / rear 32.3-38.9 mm (R5: 35 / 85 mm; OCD
  stores them negative, z down), CoG height 0.299-0.303 m. No translator warning, no lift warning
  (`lift_warnings` checks the lift clamp 2 cm below static), min bar rate K_b 65.6-102.8 kN m/rad. All 18 feasible.

- 12:29 all 53 jobs done (C0 13, C1 18, C2 10, C3 5, C4 7; none infeasible). Analysis:
  `scripts/a2_analyse.py --list lists/c0.json --list lists/round1_c1.json --list lists/round1_c234.json`
  -> `runs/a2_pilot/analysis.json`, tables in `runs/a2_pilot/analysis_tables.md`; write-up `docs/results/a2_pilot.md`.

## Round-1 result in brief
- No setup beats the fine-tuned R5 control (paired margin 0.79 s; unpaired 0.68 s). Best clean5 J: lookup04
  85.09 s, C4 rake down 85.13 s (84.96 s at its other snapshot), actor a0_median 85.14 s; control clean5 mean 85.15 s.
- Critic q1 vs -J (clean5, 22 distinct setups): rho 0.17 [-0.30, 0.57]; q1 vs -QSS lap 0.63 [0.19, 0.85];
  QSS vs J 0.08 [-0.45, 0.51]; J - QSS grows with distance to R5 (rho 0.69 [0.41, 0.81]).
- Drivable (clean5 + partial): C1 median style 6/6 (incl. the nearest extra), C1 persons 2/3/5/7 2/12, C2 6/10,
  C3 0/5, C4 7/7.
- Tests: `tests/test_a2_pilot.py` 14 passed in 12.3 s (sf70h_f1 path).

## Deviations and interpretations (all flagged; none changes a section-0 decision)
1. Actor learning rate: the R5 checkpoint carries actor_lr 1e-4, so with lr_scale 0.01 the actor moves at 1e-6 and
   the critics at 3e-6 (the review's A1 text says 3e-6 for both). Kept as the probe ran it; asserted in every job.
2. Stochastic laps also start at the R5 start speed (A7 names only the selection and reporting episodes).
3. Selection episode start: 1200 m before the line at 7.66 m/s = the env's evaluation rule (0.5 x min v_qss over
   the settle window) on R5's profile; reporting start 31.66 m/s (R5's own evaluation start).
4. Selection tie-break: more flying laps, then lower mean, then more distance driven, then the later snapshot.
5. Feasibility gate also rejects p outside [-1, 1] (not in the spec's list; no candidate hit it so far).
6. A knob within 1e-9 (relative) of the R5 value takes R5's exact value, so the control is bit-for-bit R5's setup.
7. C2 'Barcelona layouts' = both C3 track keys 'spain' (999 rows) and 'spain_pre2023' (91 rows); scored at the
   critic's Barcelona target (spain_pre2023 head). All 10 picks came from 'spain' (F1 25 x 8, F1 26 x 2); none
   infeasible.
8. C1 extra proposals ("3 nearest/farthest"): read as the 1 nearest + the 2 farthest from R5 (p distance) among
   the proposals not in the core 15. C1 infeasible proposals would be recorded, not replaced (A12 names
   replacement rules only for C2 and C3).
9. A10 seeds: (index within its group) mod 5.
10. C4 has 7 jobs: camber_rear_deg is at +1, so only -0.3 p; rake, brake bias, front ride height +-0.3 p.
    lsd_lock_coast ranked 10th of 15 by |dQ1/dp| (not in the top 4, so A13's skip did not bite).
11. sigma_seed (A9) uses clean5 and partial J (A9 does not say); clean5-only is reported next to it. The A10
    paired sd falls back to sqrt(2) sigma_seed when it has < 2 dof.
12. C4 sign checks use the paired d when the same-seed control is clean5, else the unpaired d (secondary).
13. Added an unpaired comparison (J vs the mean of the clean5 R5 controls) as a secondary column, because only R5
    seeds 3 and 4 are clean5.
14. `rlsetup/a2/joblist.py` was edited after the C0 / C2-C4 lists were written (C1 only: flatten the delivery's p).
    The lists record the code digest at their creation.
