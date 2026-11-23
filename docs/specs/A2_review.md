# A2 pilot, round 1: architect review (23 Nov 2026)

Reviewed: `docs/specs/A2_ocd_pilot.md` (draft), `runs/a2_probe/REPORT.md`, `runs/a2_probe/probe_finetune.py`,
`rlsetup/driving/{env,corners,speed_profile,qss_profile,agent,train}.py`, R5 `config.json`
(`models_main/bcn_f1_r5_step7000k/seed0`). Section 0 of the spec is binding and is not reopened here.
Labels: [F] from the formulation, [C] from the code or a check run here, [L] from literature, [J] my judgement.

Check run for this review (in memory, nothing written): QSS profile + corner table rebuilt with
`qss_profile.compute` + `corners.build` on the R5 setup and three perturbations:

| setup | QSS lap [s] | corner units | unit starts [m] |
|---|---:|---:|---|
| R5 (bcn_f1_best) | 84.738 | 8 | 737 1131 1611 2013 2446 2827 3353 3908 |
| aero_level 0.40 | 85.398 | **9** | 733 1100 1609 2011 2444 2823 3349 3907 **4271** |
| aero_level 0.60 | 84.141 | 8 | 739 1134 1613 2014 2448 2831 3355 3909 |
| roll share 0.355 | 84.659 | **9** | 737 1132 1611 2013 2446 2827 3353 3909 **4274** |

So unit detection (prominence threshold 5 m/s) changes the table's topology under small setup changes.

## Verdicts

| part | verdict |
|---|---|
| 1 fine-tune protocol | CHANGES-REQUIRED (A1-A5) |
| 2 per-setup QSS / corner tables | CHANGES-REQUIRED (A6-A7) |
| 3 J, crashes, noise | CHANGES-REQUIRED (A8-A10) |
| 4 round-1 set | APPROVE-WITH-AMENDMENTS (A11-A14) |
| 5 analysis plan | APPROVE-WITH-AMENDMENTS (A15-A17) |
| 6 compute | APPROVE-WITH-AMENDMENTS (A18) |

## 1. Fine-tune protocol

What the code does now [C]: the probe resumes `last.zip` (actor, critics, targets, Adam states, log alpha),
empty buffer (200k), no update until 5120 transitions (`resume_empty_buffer_min_batches` 10 x 512), then
gradient_steps 2 per vec step on 4 envs; `lr_scale` = 0.01 multiplies actor and critic lr only
(`agent.py`: "the entropy coefficient's lr is not scaled"), so alpha adapts at the full 3e-4 while the
networks move at 3e-6; retry starts, guard and in-loop evals off; crash emphasis on.

- **A1 (alpha) [C][J].** Freeze alpha at the R5 checkpoint value for the fine-tune (`freeze_ent_coef`,
  already in `StagedSAC`). Reason: with networks at 1% lr and alpha at full lr, about 7.4k alpha updates per
  job let exploration drift by a different amount per setup; that is a per-setup confound in J and a likely
  contributor to the 50k collapse. Target entropy stays as R5 (auto, -3). Log alpha in the job record. The
  C0 aero 0.40 jobs re-check that the frozen-alpha protocol still makes that setup drivable; if it does
  not, stop and report before C1-C4 (do not silently switch back).
- **A2 (buffer) [J].** Keep the empty buffer. Do not seed with the R5 buffer: it is base-setup dynamics,
  its share would shrink at a different rate per job only if the job length differed, and it would bias every
  setup toward the R5 car. Same protocol for every setup = fair comparison. The 5120-transition no-update
  warm-up stays.
- **A3 (schedules) [C].** Pin the probe's protocol in the job config, explicitly, not via "R5 config":
  lr_scale = 0.01 fixed, retry starts OFF, focus/guard/in-loop eval OFF, crash emphasis ON (factor 3,
  2 s), n_envs 4 in one `DummyVecEnv`, torch 1 thread, gradient_steps 2, batch 512, n-step 3, gamma 0.992.
  Retry targets come from the corner table and the crash focus state, so leaving them on would give each
  setup a different start distribution.
- **A4 (seeding / determinism) [C][J].** A fine-tune seed sets the env reset RNGs and torch. One C0 job is
  run twice with the same seed; J must be bit-identical, else the "seed noise" below is not defined.
- **A5 (checkpoint selection) [J].** The spec selects 10k vs 20k on the same deterministic episode that is
  then reported: J = min of two, which biases J low by the checkpoint-to-checkpoint spread, and more so for
  setups where the fine-tune is noisier (so not a constant offset). Fix: select on a **separate
  deterministic selection episode** with a different start (run-in 1200 m before the line, start speed fixed,
  4 laps, laps 2-4 flying; ranking: more completed flying laps first, then lower mean). Then run the
  reporting episode (A8) on **both** checkpoints and log J_10k and J_20k; J = the selected one. The cost is
  about +40 s per job and it lets the analysis measure the selection effect directly. This keeps decision
  0.2 ("keep the faster") — only the episode that decides "faster" changes.

## 2. Per-setup QSS profile and car-dependent tables

[C] The QSS profile is used by: training start speeds and the settle/demo driver (`qss_profile` docstring),
the eval start speed (f = 0.5 x min v_qss), and it is the input of the corner table (`corners.build`:
line speed profile on xi_ref -> unit detection). The corner table then feeds every R5 reward term that is
car-dependent: the speed potential Phi_v (`speed_k` 20, closeness to `table.speed(s)`), the exit term
(`exit_k`, h(v / v_qss), post-apex weight from the unit's apexes), the corner line penalty (unit windows),
the U1 split at 930 m (validated against the U1 window in `DrivingEnv.__init__`), entry/exit trackers
(bonus_in/out = 0 in R5, so they pay nothing) and retry targets. Rebuilding only the profile and not the
table would leave all reward terms on the R5 car; so yes, the table must be rebuilt.

- **A6 (rebuild speeds, freeze topology) [C][J].** Per setup: recompute the QSS profile and the table's
  speed fields (`grid`/`v`, `v_apex`, `v_qss_exit`, line lap time) from it, but keep the R5 table's unit
  list (names, apexes_m, start_m, exit_m) fixed. Reason: the check above shows a 9th unit appearing at
  ~4271 m for aero 0.40 and for roll share 0.355 — a discrete change in where the line penalty and exit term
  act, unrelated to how good the setup is. Record per job: QSS lap, n_units the free rebuild would have
  found, max |v_qss - v_qss_R5|. Cache by setup hash under the job's run folder, never in `data/`
  (`corners.load_or_build` writes missing files to `data/`; use `build` / construct in memory).
- **A7 (eval start) [C].** The reporting and selection episodes use an explicit `start_speed` equal to the
  R5 value for every setup (via `reset(options={'start_speed': ...})`), so the evaluation protocol does not
  depend on the setup. Training starts keep the per-setup profile (consistent with decision 0.3).

## 3. J, crashes, noise

[C] Frozen R5 on its own setup already crashes in lap 5 of the 6-lap episode; partial episodes will be
common. Mean over completed flying laps then rewards a setup that is fast until it crashes (survivorship).

- **A8 (J and status) [J].** Reporting episode as in decision 0.2 (6 laps from the standard start, laps 2-6
  flying). Status per job: `clean5` (5/5 flying laps), `partial` (1-4), `undrivable` (0, J = NaN),
  `infeasible`. J = mean of completed flying laps, always logged with n_flying. Primary comparisons
  (beats-control, critic Spearman) use `clean5` only; a sensitivity table includes `partial`. The
  stochastic 10 laps give clean rate and mean clean lap as the reliability column; they do not enter J.
- **A9 (noise model) [J].** 5 laps of one deterministic episode give SE ~0.02 s for that trajectory only;
  the dominant noise is the fine-tune seed, which 3 R5-setup seeds cannot estimate (sd from n = 3 has a
  95% CI of roughly x0.5 to x6) and which is likely larger off the R5 setup, where the fine-tune changes more.
  Fix in A11: 5 seeds on R5, 3 seeds each on aero 0.40 and 0.60; sigma_seed = pooled sd over these three
  setups (10 dof), reported per setup as well.
- **A10 (common seeds) [J].** Every non-control setup uses fine-tune seed (job index mod 5) from {0..4},
  i.e. a seed the R5 control also has. "Beats control" = paired difference d = J(p, s) - J(R5, s) < -2 sd_d,
  with sd_d estimated from the paired differences of the replicated aero setups (fallback sqrt(2) sigma_seed).

## 4. Round-1 set

- **A11 (C0, 12 jobs).** R5 frozen (1); R5 fine-tuned seeds 0-4 (5); aero 0.40 seeds 0-2 (3); aero 0.60
  seeds 0-2 (3). Drop the "R5 10k only" job (A5 logs J_10k for every job). This is the matched
  "fine-tune on R5" control per seed. Add a frozen-driver reporting episode (no fine-tune, ~20 s) to every
  job as a logged extra (not a selection candidate).
- **A12 (freeze the list first).** The full job list (C1 from the A1 delivery files, C2 lookup, C3 random
  with its seed, C4) is generated by rule and hashed before any non-C0 job starts; nothing is chosen after
  seeing OCD results. Infeasible candidates are recorded and replaced by the next by the same rule
  (C2: next-best feasible critic score; C3: next draw), with rejection counts logged. All 15 knobs set
  (decision 0.5).
- **A13 (C4 one-knob).** Rank knobs by |dQ1/dp| at the R5 setup but skip `lsd_lock_coast` (no OCD effect;
  log its slope rank as a finding) and any knob whose ±0.3 p move is infeasible (e.g. front ride frequency
  +0.2 p already drives the front bar < 0); for a knob at its bound (camber, lsd_lock_drive at +1) use the
  one-sided move against the R5 control. Expect brake bias / roll-share-sized effects (<= 0.07 s at
  0.1-0.2 p in the probe) to stay below sigma_seed; report "unresolved" rather than a sign.
- **A14.** C3 random: 5 is a floor reference only; claim nothing per-setup from it.

## 5. Analysis

[F][J] The critic ranks setups by human game laps (other car model, other driver, other physics); OCD J
ranks by the R5 SAC driver after 20k steps of adaptation on the OCD car. A Spearman between them measures
**transfer of the game-learned ordering to this simulator with this driver**, not the critic's correctness
and not real-car quality. Also, J = setup effect + adaptation gap: the probe's aero 0.40 job is 1.9 s slower
than R5 while QSS differs by 0.66 s, i.e. most of the difference there is the driver, not the car.

- **A15.** Report next to J: QSS lap and gap = J - QSS lap, and both vs distance to the R5 setup.
  Correlate q1 with -QSS lap (driver-free) as well as with -J; partial Spearman of q1 vs -J given distance
  to R5. Report Spearman within each group and pooled (pooled mixes group means: C2 is top-q1 by
  construction, C3 is random), each with bootstrap CI; with ~40 clean setups the CI will be wide — say so.
- **A16 (claims).** May claim: OCD-measured lap times of these setups for this driver/protocol; whether
  the game critic's ordering agrees in OCD (with CI); the fine-tune's effect and seed noise; whether QSS is
  a usable proxy. Must not claim: that a setup is better in general / on the real car, that the critic is
  wrong, or anything about setups that differ from R5 by less than 2 sd_d.
- **A17.** Log J_10k/J_20k (A5) and report the mean selection effect; flag setups where the choice flipped
  the ranking.

## 6. Compute

- **A18 [C][J].** With A5/A11 about 54 jobs x ~5 min = ~4.5 process-hours. Run C0 first with 4 processes while
  the other job runs; go to at most 8 only when it has finished (the M4 has 4 P + 6 E cores; 8 processes
  plus a 4-worker job oversubscribes). Results must not depend on concurrency (one process per job,
  1 torch thread; verified by A4). Gate after C0 (report, do not continue automatically) if any of: A4
  not bit-identical; aero 0.40 undrivable under A1; R5 fine-tuned J worse than frozen R5 by > 0.3 s on
  average; sigma_seed > 0.3 s (then most C1-C4 differences would be unresolvable and the round needs a
  decision).

## Risks to watch

| risk | metric |
|---|---|
| fine-tune degrades the driver (cf. 50k collapse) | J_20k - J_10k, clean5 rate, stochastic clean rate vs frozen |
| seed noise swamps setup effects | sigma_seed (A9) vs spread of J across C1/C2 |
| adaptation gap confounds setup ranking | gap = J - QSS vs distance to R5 |
| reward/table artefacts | free-rebuild n_units != 8 jobs vs J residual |
| selection optimism | mean(J_selected - J_reporting-at-other-ckpt) |

## Questions for Ibrahim
1. A1: alpha frozen at the R5 value during fine-tune (recommended), or keep the probe's free alpha?
2. A6: freeze the corner-unit topology to R5 and rebuild only speeds (recommended), or full rebuild per setup?
3. A8: for the later setup-agent loop (not round 1), how should a partial/crashed det episode be scored
   (exclude, lexicographic, or a penalty)? Round 1 only reports it.
