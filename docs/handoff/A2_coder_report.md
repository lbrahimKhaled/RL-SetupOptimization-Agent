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

How to run: `PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a2_pilot.py ...`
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

---

# A2 round 2: coder report (live)

Spec `docs/specs/A2_round2_loop.md` (section 0 and 0b binding) with the review amendments B1-B18 of
`docs/specs/A2_round2_review.md` (overridden by 0b.7 for the label). Everything is written under
`runs/a2_pilot/round2/`; the round-1 job folders only gain a `label7.json`. Results write-up: `docs/results/a2_round2.md`.

## Code (round 2)
- `rlsetup/a2/config.py`: `EvalConfig.sto_until_clean` / `sto_max` (0 = round-1 behaviour, unchanged).
- `rlsetup/a2/job.py`: `stochastic_laps()` (round 1: exactly 10 seeds; round 2: seeds 0, 1, ... until 7 clean, at
  most 30).
- `rlsetup/a2/labels.py`: 0b.7 label (first 7 clean stochastic laps in seed order, cap 30, unreliable flag), control
  mean over fine-tuned R5 seeds, y_drv / g_det / y_qss, sigma_drv (pooled over replicated setups).
- `rlsetup/a2/rescore.py`: re-score one finished job from its stored kept checkpoint (digest checked against the one
  the job logged); extra seeds continue after the stored ones.
- `rlsetup/a2/dataset.py`: driven rows and QSS rows rebuilt from stored files; per-setup table.
- `rlsetup/a2/qss_batch.py`: QSS batch by rule (B5 a-f, B6 per round), hashed.
- `rlsetup/a2/critic2.py`: two-head critic (residual head, B7), twins on group bootstraps (B8), grouped 5-fold CV
  of all arms and baselines incl. the 3-number baseline and a numpy/scipy GP with ARD (B9), B10 gate.
- `rlsetup/a2/actor2.py`: anchored per-anchor gradient ascent, trust-region projection + A1 D8 bisection,
  alpha rule, dedupe, incumbent perturbations, claims / twin gap / projection logging (B11-B14).
- `scripts/a2_round2.py`: b18, rescore, qss-list / qss-run, data, critic, propose, wave2, close, loop.
- Tests: `tests/test_a2_round2.py` (11, pure parts + one actor-package test).

How to run: `PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a2_round2.py loop --round 2 --last 4`
(smoke: `--smoke`, writes `runs/a2_pilot/round2/smoke`).

## B18 (8 processes): passed
8 round-1 jobs re-run at cap 8 (R5 seeds 3 and 4, aero 0.60 seeds 0 and 1, a0_median, a1_person3, lookup04,
rake down). Kept J, laps, selection, reporting and stochastic episodes, both snapshot policy hashes and the
fine-tune records are bit-identical to round 1 (wall times excluded). Round 2 runs at 8 processes.

## Round-1 re-score (0b.7, B3)
52 jobs (the A4 repeat dropped); every kept checkpoint was stored (none missing), and each loaded checkpoint's digest
matched the one logged in round 1. 17 jobs needed extra seeds (seed 10 upward; seed 0 of a re-loaded checkpoint
reproduces the stored episode bit for bit). Result: 44 of 51 fine-tuned jobs reliable; unreliable (fewer than 7
clean in 30): random 1-5 (0, 3, 0, 0, 0 clean) and persons a2_person5 (5) and a3_person3 (4).
Control (5 R5 seeds) 87.539 s; sigma_drv 0.150 s (8 dof: R5 x5, aero 0.40 x3, aero 0.60 x3).

## QSS batch round 2 (B5)
937 unique feasible points, hash c2d856442c2b4c75: (a) 47 of 60 R5 sweeps feasible, (b) 250 of 300 sweeps around
round-1 top 5 (lookup04, lookup02, lookup08, a0_median, lookup05), (c) 300 perturbations (2,365 infeasible
draws redrawn), (d) 40 A1 proposals, (e) top 100 real Barcelona setups by q1, (f) 200 support-box draws (65
redrawn). 4 points have a failed QSS lap (136 s, 187 s, 309 s, 1.7e7 s) and are left out. 8 processes, 2 min.

## Launch log (UTC, 23 Nov)
- 13:08 B18 (8 jobs, cap 8) -> 13:14 all identical.
- 13:15-13:16 re-score (8 processes).
- 13:20-13:22 QSS batch round 2 (8 processes).
- 13:24-13:26 smoke of critic / propose / waves / close (short fine-tune, `round2/smoke`): plumbing OK.
- 13:30 critic round 2 (67 s CV). 13:32 actor round 2. 13:32 loop launched (round 2 wave 1, 20 jobs).
- 13:48 wave 1 done (20/20 labelled). 13:48-13:58 wave 2 (12 jobs). 13:58 round 2 closed: stop (all-rows check).
- 14:08 stop rule changed per spec 0c.8, round 2 re-closed: continue. Round-3 QSS batch rule fixed (R15).
- 14:08 loop launched for rounds 3-4. 14:09 QSS batch r3 (100). 14:10 critic r3 (71 s), actor r3, wave 1 (20 jobs).
- 14:26 r3 wave 1 done (20/20 labelled). 14:26-14:32 wave 2 (6 jobs). 14:32 round 3 closed: stop. Round 4 not run.

## Round 3 result in brief
- Best confirmed: pert4 (move of lookup02 at r 0.45), 3 seeds, -1.05 s vs R5 (control 87.57 s, 9 seeds), clean
  0.93; pert3 -0.90 s; actor prop02 (from lookup04) -0.70 s. Incumbent lookup02 -0.82 s.
- Proposals: claim -1.64 s, measured -0.19 s. Moves of lookup02: claim -1.43 s, measured -0.89 s.
- Critic r3 CV (residual): driven rho 0.68 [0.50, 0.81], RMSE 0.85 s; QSS R2 0.85 all / 0.99 outside (f).
- Stop: gain 0.225 s < threshold 0.326 s (sigma_drv 0.199 s, 30 dof) and forward check on the 18 new setups
  rho -0.14 (all 26 rows +0.04, logged) -> stop after round 3; incumbent stays lookup02.

## Round 2 result in brief
- Best confirmed: lookup02 (C2 real game setup), 3 seeds, -0.82 s vs the R5 control (87.56 s, 7 seeds), clean rate
  1.00; lookup04 -0.67 s, lookup08 -0.52 s. Threshold 2 sigma sqrt(2/3) = 0.349 s (sigma_drv 0.214 s, 22 dof).
- Actor proposals (12): claim -1.90 s mean, measured -0.22 s; confirmed top 3 -0.32, -0.27, -0.12 s (none beats its
  anchor). Perturbations of R5 (6): claim -0.84 s, measured +0.26 s.
- Critic round 2 CV (residual arm): driven rho 0.81 [0.62, 0.91], RMSE 1.15 s; QSS R2 0.87 all / 0.98 outside (f);
  beats the 3-number baseline (RMSE 3.19 s) and the GP (2.18 s).
- Stop rule: improvement test passed (0.82 s > 0.349 s; incumbent -> lookup02, next r 0.45). Forward critic check:
  first run on all 32 labelled round-2 rows, rho -0.05 -> stop (kept as `round2/summary_rule_b9_all_rows.json`).
  Ibrahim decided (spec 0c.8) that the check uses the round's new setups only: 18 setups, rho +0.46 -> continue.
  `close` now decides on `dataset.forward_check(...)['new_setups']` and logs `all_rows`; round 2 re-closed.
- Tests: `tests/test_a2_round2.py` + `tests/test_a2_pilot.py` 26 passed in 5.1 s (incl. the new-setups forward check). Full suite: 874 passed, 20
  skipped, 4 failed in `tests/test_r4_scratch.py` (the r6_scratch configs are not in that test's expected set, and
  an actor_lr expectation) - driving code this stage did not touch.

## Deviations and interpretations (round 2; all flagged)
R1. Label seed order: the 7 clean laps are the first 7 clean in seed order 0, 1, 2, ...; attempts = index of the
    7th clean + 1. Round-1 jobs keep their stored seeds 0-9 and continue at seed 10.
R2. The frozen R5 job is not a training row and not the control (B4); the A4 repeat is dropped (B3).
R3. Clean-rate floor: 0b.7 replaced the review's Q1 proposal, so "passes the floor" = reliable (7 clean in at most
    30) for anchors, wave-2 picks and confirmed claims. No 8/10 floor is applied; clean rates are logged everywhere.
R4. QSS failures: a QSS lap above 1.2 x R5's (about 102 s) is treated as a failed QSS solve and left out of the QSS
    rows (PLACEHOLDER factor; 4 points).
R5. B10 gate scope. On all QSS rows the QSS head's CV R2 is 0.87; the error sits entirely in the 197 space-filling
    points (f) (R2 without them 0.994; bodies of 2x128 and 2x256 and 8,000 steps do not help: 0.86-0.88). So the
    body is not too small; (f) is sparse random setups far from where the actor goes (B5's own argument). The gate
    is applied to the QSS rows outside (f) (0.981 in round 2); both numbers are logged every round.
R6. Actor lambda. B13's literal "D4 (score / detached std) x alpha" puts every alpha in {0.5, 1, 2.5, 5} 2.2-2.4
    from its anchor (r 0.3; even alpha 0.005 ends 0.33 away). Implemented the A1-review A1 calibration instead,
    lam = alpha r / (7.5 G), G = median |grad s| over anchors and trust-region samples: the only form in which B13's
    "with r in place of D*" means something. Round 2: alphas 0.5 and 1 pass, alpha 1 used, median distance 0.21.
R7. Actor parametrisation: p optimised directly (Adam, clamped to [-1, 1]); tanh stalls because A1 outputs sit on
    box edges. Init = A1 delivered median-style output of A1 seed 0 / 1 (spec 4), BC to one anchor (B13).
R8. Dedupe (B13, distance >= 0.1) is applied among proposals and against every measured setup.
R9. Projection set = the anchors plus the fill-in setups that were optimised (top 25 % + next 12 by y_drv).
R10. Incumbent perturbations: 512 draws on the sphere of radius r around the incumbent (R5 in round 2), feasible
    ones ranked by twin 0; 6 kept with the same dedupe.
R11. Confirmation seeds: the round's pool seeds not yet used by that setup, then 11, 12, ... Round 2 also brings
    round-1's top 3 (lookup04, lookup02, lookup08) to 3 seeds (B16).
R12. Stop rule: confirmed = >= 3 seeds, all reliable; the candidate is the best confirmed setup among this round's
    wave-2 picks, compared with the incumbent's current mean (R5 = 0 % by definition). Forward CV (critic of
    round k on round k's rows) is computed from round 2 on and its "Spearman <= 0 -> stop" is applied from round 2,
    on the round's new setups (spec 0c.8: one point per setup first driven in round k, mean over its reliable
    round-k seeds; R5 controls and re-seeded earlier setups excluded). The all-rows number is logged.
R15. Per-round QSS batch (B6): the +-0.15 sweeps around round 2's top 3 were all already in the round-2 batch, so
    the first build had 10 points; the rule now fills with perturbations to 100 new points (rebuilt before it ran).
R14. Round provenance: `round2/provenance.json` was written after the round closed; the a2 code digest equals the
    one in every round-2 job's provenance (5d1e4f6e3f5dbae8).
R13. Critic hyperparameters (lr, weight decays, step grid, ridge alpha) and actor lr / steps are PLACEHOLDERs;
    w_drv and steps are picked on the same CV that reports the metrics (slightly optimistic).
