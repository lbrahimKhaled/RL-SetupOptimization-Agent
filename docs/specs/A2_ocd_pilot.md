# A2 pilot — scoring proposed setups in OCD with the R5 driver (round 1)

Status: APPROVED WITH AMENDMENTS — binding amendments A1–A18 in `docs/specs/A2_review.md` override this text where they differ (23 Nov 2026). Branch `a2-pilot` (from `sf70h-f1`).
Goal: see what happens when setups from the setup agent, the game critic and controls are driven in OCD.
No critic or actor update in this round; round 1 is measurement only.

## 0. Ibrahim's decisions (23 Nov 2026)
1. TD3's Q / realism prior stays the C3 critic (T0|E, OLD build); the setup signal is to come from OCD.
2. Scoring per setup (PROJECT_CONTEXT 11.8): fine-tune the R5 driver **20k env steps** on the setup, checkpoints
   at 10k and 20k, keep the faster; then **1 deterministic 6-lap episode (5 flying laps) + 10 stochastic 1-lap
   episodes**.
3. The fine-tune reward's QSS speed profile (and corner table if it depends on the car) is **recomputed per
   setup**.
4. Round 1 size: **~50 setups** (controls first).
5. HARD RULE: all 15 critic knobs are set in OCD for every setup; nothing dropped.

## 0b. Ibrahim's answers to the review (23 Nov 2026)
6. The SAC entropy coefficient α is frozen at R5's value during every fine-tune.
7. The reward keeps R5's corner-unit layout; only the speed fields are rebuilt per setup (review A6).
8. Scoring of partial laps in the later setup-agent loop: open, decided after round 1.

## 1. Facts this builds on (runs/a2_probe/REPORT.md)
- Driver: `models/bcn_f1_r5_step7000k/seed0` (SAC, Barcelona `Catalunya`, car `sf70h_f1`). Deterministic eval
  reproduces bit-exactly; flying lap 85.27–85.37 s; deterministic lap-to-lap sd 0.03–0.05 s; stochastic sd
  0.17–0.20 s, 23/25 clean.
- All 15 critic knobs are settable through `DrivingEnv(setup=...)` / `reset(options={'setup': ...})`; brake bias
  is applied by the backend wrapper; `lsd_lock_coast` has no effect in OCD (kept, flagged).
- Non-critic OCD knobs stay at the R5 setup (incl. `heave_freq_front_hz` = 10 Hz, outside its KNOB bound — as R5
  was trained; flagged).
- Frozen driver crashes on aero ±0.2 p; a 20k fine-tune (184 s, 4 envs) made aero 0.40 drivable; 50k got worse.
- ~4 min per setup on one process.

## 2. Setup scorer (one job per (setup, seed))
1. Input p (15 knobs, normalised, KNOB_ORDER) → physical (`rlsetup/critic/knobs.denormalise`) → R5 setup with
   those 15 knobs replaced. Feasibility first: K_b ≥ 0 (`knob_feasibility`), `ocd_lap.translator` warnings and
   `ocd_lap.aero_map.lift_warnings`; an infeasible setup is recorded as infeasible and not driven.
2. QSS profile for this setup (the same builder R5's profile came from), cached by setup hash.
3. Fine-tune: R5 weights, the R5 training config (reward terms, hyperparameters) with the new setup and profile;
   20k env steps; evaluate the deterministic 6-lap episode at 10k and 20k; keep the checkpoint with the lower
   mean flying lap (a crash in the det episode ranks below any clean result).
4. Evaluation of the kept checkpoint: det 6-lap episode (laps 2–6 flying) and 10 stochastic 1-lap episodes
   (fixed eval seeds 0–9).
5. Score: **J = mean deterministic flying lap [s]** over the completed flying laps; also n_flying_completed,
   det crash lap/position, stochastic clean rate and mean clean lap, QSS lap time of the setup, fine-tune wall
   time. A setup with no completed flying lap has J = NaN ("not drivable after fine-tune").
6. Everything a job needs is in its config (setup p and physical values, seeds, code digest, provenance); jobs
   resume by hash; ≤ 8 processes.

## 3. Round-1 set (~50 jobs)
- **C0 controls (8 jobs):** R5 setup frozen (no fine-tune, 1 job); R5 setup fine-tuned with 3 seeds (what the
  fine-tune alone does, and its seed noise); aero 0.40 and 0.60 fine-tuned (1 seed each, probe repeat); one more
  seed of the R5 setup at 10k only.
- **C1 actor (≈ 18):** the A1 delivered actor's Barcelona proposals at uniform game flag: 5 seeds × {median style,
  2 Barcelona person styles chosen to be far apart} = 15, + the 3 proposals nearest/farthest from the R5 setup
  if the A1 delivery gives more.
- **C2 critic lookup (≈ 10):** the 10 distinct real game setups on the Barcelona layouts with the best C3 critic-1
  score at uniform flag and median style.
- **C3 random (5):** feasible setups drawn uniformly in the round-E support box (fixed seed).
- **C4 one-knob (≈ 8):** R5 setup with one knob moved ±0.3 p for the four knobs with the largest |∂Q1/∂p| at
  the R5 setup (critic 1), to check the critic's local slope against OCD.
Seeds: one fine-tune seed per setup except C0. All jobs log the C3 critic's q1/q2 for the setup (median style,
uniform flag, Barcelona head).

## 4. Analysis (docs/results/a2_pilot.md)
- Table of all setups: J, clean rates, QSS lap, critic q1, distance to R5 setup and to the game support.
- Fine-tune effect and noise: R5 frozen vs fine-tuned (3 seeds), seed sd of J — this is the resolution of the
  whole loop.
- Which setups beat the fine-tuned R5 control by more than 2 seed sd.
- Critic vs OCD: Spearman of q1 vs −J over drivable setups (with a bootstrap CI); one-knob sign agreement.
- Actor vs lookup vs random: median J and best J per group.
- QSS lap vs J (is QSS a cheap proxy?).
- Limitations: one driver, one track, one fine-tune seed for most setups.

## 5. Not in round 1
Critic fine-tuning on OCD data, actor updates, CMA-ES/BO baselines, AC.
