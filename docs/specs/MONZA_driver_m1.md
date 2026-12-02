# M1: Monza driver, fine-tuned from R6b (run `monza_f1_m1`)

Status: architect spec, 27 Nov 2026. Not implemented. Inputs: `docs/handoff/MONZA_probe_coder.md` (the probe),
`runs/mac/D2/bcn_f1_r6b/seed0/config.json`, `rlsetup/driving/{train,callbacks,agent,evaluate}.py`,
`scripts/track_transfer_probe.py`, and the `bcn_f1_r6_scratch` and `bcn_f1_r6b` evals.jsonl.
Labels: [F] formulation or Ibrahim's decision, [C] code or measured data in this repo, [P] paper (taken from the
web-researcher notes `docs/research/driving_agent_sota.md` / `full_throttle_sac.md`; not re-read today), [J] my judgement.

## 0. Decided by Ibrahim (not reopened)
1. Init = R6b `runs/mac/D2/bcn_f1_r6b/seed0/checkpoints/best_aided.zip` (sha256 a57d0136..., asserted on load), fine-tuned
   on Monza. Purpose: a good Monza driver for the later Monza setup-agent generalisation test, plus a measurement of the
   driver's own transfer.
2. Files: only the BEST Monza and the BEST Barcelona checkpoints, plus one rolling resume set (overwritten in place).
   No periodic checkpoint series and no buffer dumps beyond one resume copy. The R6b folder is read-only.
3. Hardware: the Mac (about 255 env steps/s, learner-bound). An overnight run is fine.

## 1. Evidence this spec rests on
- [C probe] Zero-shot: 0/5 det flying laps and 0/20 stochastic laps on Monza. Every attempt is off at U1 (Rettifilo),
  with no braking. The scripted demo driver laps Monza cleanly at 0.6 and 0.8 x v_qss.
- [C probe] 100k fine-tune, empty buffer:
  - base lr (actor 1e-4, critic 3e-4): U1 braking learned by 25k (first brake 914 -> ~510-650 m), critic loss 17-28,
    alpha 0.061 -> 0.28 -> 0.17. No clean lap.
  - lr x 0.01 (R6b's actual regime): critic loss 1,061 -> 82 (unfit), alpha 0.9 at 25k, braking lost again by 50k.
- [C bcn_f1_r6_scratch, Barcelona, demos + BC, lr decay 3M -> 6.2M]:
  - first clean det lap at 250k; sto 10/10 at 400k; det lap 2 86.44 s at 1M, best 85.49 s by 3M.
  - **During the decay**: best 85.49 -> 84.52 s (R6b level, 1.055 x QSS-on-line) by 6.0M, sto clean 0.9-1.0, alpha
    0.062 -> 0.049.
  - This is the only measured route to R6b quality. R6b itself (1M at lr floor) gained 85.27 -> 84.51 s.
- [C A3] Per-setup fine-tunes run 10k steps at lr x 0.01 with alpha frozen. The base driver therefore has to be
  reliable, and settled at a low lr.
- [P ACGYM24, Remonda et al. NeurIPS 2024] They omitted SAC fine-tuning across tracks "due to poor performance". So a
  warm start across tracks is not known to work for SAC; the stop rules in section 5 guard this.

## 2. Settings (choice, then why)
### 2.1 Initialisation
- Load the actor, both critics and targets, log alpha (0.0607) and the three Adam states from R6b. This is what the
  probe's lr1 run did, and it learned. [C]
- The step counter starts at 0. The source lifetime (7M offset + 1M = 8M) is recorded in provenance only.
- `lifetime_schedules = False`: every schedule runs on this run's own step axis. Note: the checkpoint has
  `lr_scale` 0.01 pickled. LrDecayCallback must overwrite it with 1.0 at step 0; assert this in status.json. [C]
- No BC. Ibrahim chose R6b as the init [F]. Thirty BC epochs on a 0.5-0.8 x v_qss scripted driver would replace the
  R6b actor: the run would turn into a from-scratch run, and the transfer measurement would be lost. [J]

### 2.2 Environment on Monza
Everything is R6b's `env` block except the fields below (`transfer_env_config` already enforces this [C]).
- Track `Monza`.
- xi_ref: **IQP w3.0**, the same construction as R6b. The obs holds e, heading error and 20 preview points of xi_ref,
  so the line rule is part of the driver's definition.
  - Measured on Monza [C]: fit 100 %, clearance +0.32 m (Barcelona +0.01 m), so it is not tighter than on Barcelona.
  - w4.0 is rejected for this run: it changes the driver definition, and the transfer measurement then mixes two
    changes. [J]
  - Commit the probe's CSV byte-identically as `docs/results/monza_line/line_iqp_w3.csv` (strict provenance).
- Apex split: no manual split points (930 m is Barcelona's). Every unit splits at its last apex.
  - So the U1/U2 chicanes are strict-line through their first apex. That is where R6b leaves the track. [C]
- Reward weights: **unchanged per metre**: line k 0.0705 / pre-apex 0.141, bands 0.5 / 0.2 m, cap 0.5, exit
  20/150 per m, speed potential 20 (sigma 0.3), penalties, gamma.
  - Why [F, J]: reward (1) fixes c "constant and the same for all drivers". The per-metre weights set the local
    speed-vs-line trade-off, and that trade-off defines the driver.
  - The per-lap rule (0.083) would make the trade-off depend on how much of a track is corners. That is a
    track-dependent driver, which confounds the cross-track test. It would also move the critic's target scale
    on top of the track change.
  - Consequence: Monza's line and exit terms are a smaller share of the lap (exit max 137 per lap = 2.4 % vs 3.5 %).
    That is accepted.
- Speed-potential and exit targets come from the Monza QSS on the line (86.54 s), as the code defines them.
- Car sf70h_f1, brakes 15 kN m, ERS and DRS off, throttle remap (0.70, 0.85), obs layout and scales, action repeat 2,
  and the start rule (random s, 0.3-0.7 x v_qss; settle check 174/174 OK [C]) are all unchanged.
- Setup: **OPEN Q1** (recommendation: `bcn_f1_best`).
- Retries (p 0.75, learn 150 m before the braking point) and crash emphasis (x3, last 2 s) are **on from step 0**:
  `env.retry.start_step = 0`, `crash_emphasis.start_step = 0`.
  - The probe ran this way [C], and on R6b's lifetime axis both were already on.
  - Waiting 500k (the scratch rule) would waste the phase where 46-71 of every ~50-76 training episodes end at U1. [C, J]

### 2.3 Replay buffer and demos
- 1M capacity. **Prefill with Monza demos**: the Barcelona recipe's demo config (200k transitions, noise
  (0.05, 0.1, 0.1), fraction 0.5-0.8, gate 0.8), collected on the Monza env, about 2 min. **No R6b or Barcelona rows.**
- Why demos [C, P, J]:
  - The probe's failure is exploration. In 100k steps the buffer never held a single chicane passage at a survivable
    speed, and the critic only ever saw crashes there.
  - RLPD (Ball et al., ICML 2023, via driving_agent_sota.md section 4): online SAC with prior data in the buffer plus a
    LayerNorm critic. Our critic has LayerNorm (`critic_layernorm: true` [C]).
  - The scratch recipe's demo prefill is our own Barcelona evidence.
  - Uniform FIFO sampling gives an annealed mix with no new code: demos are about 2/3 of batches at 100k online steps,
    1/3 at 400k, and overwritten after 800k. This is close to PIA26's annealed offline weight and RLPD's 50/50 cap [P].
- Why no Barcelona rows: OPEN Q2. My recommendation is none, for three reasons. Barcelona rows with no Barcelona
  rollouts are stale offline data (the extrapolation risk WSRL describes). They also change the run's purpose (a
  two-track rehearsal run). And they blur the forgetting measurement Ibrahim asked for. [J]

### 2.4 Critic warm-up
- **No offline critic grad steps. Then 20k env steps with actor and alpha frozen** (R6b's value), critic training at
  base lr on demos plus the frozen R6b policy's own Monza rows. Then unfreeze.
- Why:
  - WSRL (ICLR 2025, via the research note): a short warm-up of rollouts from the pretrained policy recalibrates Q
    before actor updates and avoids "unlearning". [P]
  - The R6 amendment: an offline phase drifted a converged critic, and 100k frozen collapsed (Q 236 -> 45), while 20k
    worked for R6b. [C]
- The critic check at the first eval after the unfreeze stays an event only (tol 0.08).

### 2.5 Learning rate
- Actor 1e-4 (`warm.actor_lr`), critic 3e-4, **scale 1.0 from step 0 to 3.0M**.
- Then a **linear decay to 0.01 between 3.0M and 6.0M**, held at the floor to 6.5M. Alpha's lr is not scaled, as in
  every run.
- Why:
  - [C probe] At x0.01 the critic cannot fit Monza's returns in 100k, and the actor loses the braking it learned. That
    regime is a per-setup polish, not a track change.
  - [C r6_scratch / R4_lrd, DECISIONS #30] Final pace and reliability come from the decay (85.49 -> 84.52 s; sto 61 %
    -> 87 % in R4_lrd).
  - [J] Ending at the floor leaves the Monza driver in the same regime as R6b, so A3-style 10k fine-tunes at x0.01
    mean the same thing on Monza as on Barcelona.
  - `lr_decay.*` and `total_timesteps` are resume-overridable [C], so Ibrahim can start the decay early at the
    3M check (section 5).

### 2.6 Alpha
- **Learned**, target entropy -3 (= -dim A, the SAC default; Haarnoja et al. 2018b, Table 1 [P]), alpha lr 3e-4,
  starting at R6b's 0.0607. Frozen only during the 20k critic phase.
- Why:
  - The probe's excursion at base lr (0.061 -> 0.28 -> 0.17 within 100k) is auto-alpha doing its job. Crash-driven
    saturated actions push entropy below -3, alpha rises, and exploration rises with it on a new track. [C, J]
  - The 0.9 spike happened only at x0.01, where the actor could not follow and alpha (unscaled lr) carried the whole
    constraint. Section 2.5 removes that regime. [C]
  - r6_scratch shows alpha settling at 0.05-0.06 on its own during the decay. [C]
  - Freezing alpha at 0.06 would remove the exploration increase. `auto_0.1` would only start further from R6b's
    equilibrium.
- A3 later freezes alpha at the final value, so the end-of-run alpha matters. It is logged with every eval.

### 2.7 Unchanged hyperparameters (R6b)
4 subprocess envs (spawn), UTD 0.5 (2 grad steps per vector step), batch 512, n-step 3, gamma 0.992, tau 0.005,
net 3x256, 2 critics with LayerNorm, torch 1 thread, seed 0, no low-noise envs, no focus. [C]

### 2.8 CollapseGuard
- On, with R6b's settings: threshold 0.4, window 200k after the unfreeze, 8 probe starts built on Monza. The baseline
  is the R6b probe on Monza.
- That baseline is weak (R6b crashes at the first corner), so the guard only catches a total collapse. It is cheap. [J]

## 3. Evaluation and the "best" rule (both tracks)
Protocol per eval, the same on both tracks (A3/probe style; seeds as R6b, eval.seed 0) [C]:
- 1 det episode of **6 laps** from the eval start (200 m run-in at 0.5 x v_qss; laps 2-6 are flying).
- 10 stochastic 1-lap episodes (torch seeds 0-9; lap 1 includes the run-in).
- Off-track ends an episode, so every completed lap is clean.

Cadence:
- **Monza every 100k** (about 35 s per eval with laps completed).
- **Barcelona every 250k**, using R6b's env config verbatim (Catalunya, line_iqp_w3.csv, split 930 m, data/ caches),
  built in the main process.
- Both at step 0 and at the end.
- [J] 100k is about 6.5 min of training. That keeps eval overhead under 10 % and keeps the number of "best" looks
  (selection bias) at 66.

Recorded per eval and track: `det_flying_s` (list), `det_fastest_s`, `det_n_flying`, `sto_clean`, `sto_fastest_s`,
`sto_mean_clean_s`, fail sites per unit, alpha, policy entropy, critic loss, Q vs MC, lr_scale, gap = det_fastest_s /
QSS-on-line (Monza 86.54 s, Barcelona 80.10 s).

Best rule, the same for each track (eval steps > 0 only; the step-0 Barcelona eval is the R6b reference: det 84.51 s,
sto 19/20 in the probe):
- Eligible if `det_n_flying >= 2` **and** `sto_clean >= 7/10` (threshold: OPEN Q3).
  - Why: Ibrahim's metric is the fastest lap [F, A3 item 7], but A3 showed that fine-tunes cost clean rate. A base
    under 7/10 makes "7 clean in 30" labels fail.
  - Requiring all 6 det laps would disqualify R6b itself (off in lap 5 on Barcelona). [C]
- Score: `det_fastest_s` (deterministic, so exact per checkpoint).
  - If two scores are within 0.05 s: more `sto_clean` wins, then the lower `sto_fastest_s`.
  - The stochastic fastest-of-10 is not the primary score. It is a noisy order statistic with a run-in in lap 1. [J]
- A new best overwrites `checkpoints/best_monza.zip` or `checkpoints/best_bcn.zip` atomically. Its step and score go
  to status.json.
- Reported result: `best_monza.zip` re-evaluated after the run on fresh seeds (900-909, the A3 protocol), not the
  in-loop number (winner's curse). `last.zip` gets the same re-eval as a check on the end of the decay.

## 4. Files (disk)
Run dir: `runs/mac/D2/monza_f1_m1/seed0/`.

Kept:
- `checkpoints/best_monza.zip`, `checkpoints/best_bcn.zip` (about 7.8 MB each).
- Rolling resume set: `checkpoints/last.zip` + `replay_buffer.pkl` (about 1.3 GB), both overwritten atomically at
  every Monza eval, so they stay paired (QA D2 m4). There is a transient second copy (+1.3 GB) during the rename.
- Det traces only for the current best per track and for the last eval (overwritten).
- Logs: evals.jsonl, status.json, provenance.json, sb3/TB.

Not written:
- no `step_*.zip` (`checkpoint_interval` None),
- no `best.zip` / `best_aided.zip`,
- no `bc/`,
- no buffer at any other cadence.

Expected peak: about 3 GB, plus the Monza demo npz cache in data/demos (about 0.1-0.3 GB, needed only at launch;
estimated, not measured).

The R6b folder is opened read-only, and its sha256 is asserted.

## 5. Budget, stop rules, wall time
- Budget **6.5M env steps** (the r6_scratch schedule that reached R6b level). No automatic plateau stop: it would cut
  the decay, which is where the reliability comes from [C r6_scratch].
- E1 (at 750k): stop and report if no eval up to then had `det_n_flying >= 1` and the best `sto_clean` is <= 2/10.
  - Why: r6_scratch had both by 250-400k on Barcelona; x1.4 for Monza's fewer corner passes per step [C probe] puts it
    at about 560k.
- E2 (at 2.0M): stop and report if the best `det_fastest_s` > 94.0 s (1.086 x 86.54; Barcelona scratch reached that
  ratio at about 0.75-1.2M).
- If E1 or E2 fires, Ibrahim decides the next step (for example a Monza from-scratch control); M1 does not pick.
- 3.0M check (lead to Ibrahim, nothing automatic): best Monza lap and the sto rate trend. Ibrahim may start the decay
  early (`--set lr_decay.start_step=...`).
- Stop on Monza results only. Barcelona forgetting is measured, never a stop.
- Wall, Mac, caffeinate, 4 envs:
  - training 6.5M / 255 = 7.1 h; evals about 0.6 h (66 Monza + 27 Barcelona); demos plus setup 5 min.
  - **About 8 h in total (7.5-8.5 h).** E1 fires at about 1 h, E2 at about 2.4 h.
- Run under the Mac keeper (resume from last.zip + buffer).

## 6. Code work (rl-coder; ocd_first_lap untouched)
1. A cross-track warm start (for example `warm.transfer=True`).
   - It loads everything in section 2.1 with no init buffer.
   - Env diffs allowed only in {track, reference, reward.split_units, reward.split_at_m, retry.start_step, eval_laps};
     anything else -> init_mismatch.
   - It asserts the source sha256 and runs the demo prefill (ensure_demos + prefill_replay_buffer, no BC).
2. A second eval-env set (Barcelona), with its own interval. Both tracks get the section 3 fields and best rule.
3. `checkpoint_interval=None` disables CheckpointCallback (today `int(None)` fails, and 0 divides by zero) [C].
4. Monza tables via the standard keyed caches, or committed paths. The xi_ref CSV is committed (section 2.2). The
   probe's `sha_line_setup.py` one-line fix and `track_transfer_probe.py` are committed before launch
   (strict_provenance).
5. E1/E2 as a callback that stops gracefully (saves last + buffer, stop_reason `escalate_E1|E2`), so a run can resume.
6. Preset `monza_f1_m1` plus `monza_f1_m1_smoke` (150k; Monza eval every 25k with 3 stochastic laps, Barcelona at 0
   and 150k).

## 7. Before launch (sim-runner)
- The smoke passes, and:
  - step-0 Barcelona reproduces R6b bit for bit (det lap 2 84.5078785667945 s);
  - step-0 Monza reproduces the probe (off U1 at about 934 m);
  - lr_scale is 1.0 at step 0, and retries plus crash factor 3 are active at step 0;
  - the prefill count is 200k, and the demo gate passes on Monza;
  - only the section 4 files exist;
  - the R6b sha is unchanged after the run.
- Full test suite green except the 4 known failures.

## 8. Layer verdicts
| Layer | Verdict |
|---|---|
| Init (R6b, no BC) | APPROVE [F] |
| Env, obs, actions, line w3.0, split rule | APPROVE (only track, line and split points change) |
| Reward weights per metre unchanged | APPROVE-WITH-NOTES (Monza's corner terms are a smaller share of the lap) |
| Buffer: Monza demos, no Barcelona rows | APPROVE-WITH-NOTES (Q2) |
| Critic warm-up 20k frozen, 0 offline | APPROVE |
| lr: R6b's x0.01 | CHANGES-REQUIRED: base lr, then the decay of section 2.5 (probe evidence) |
| Alpha learned, target -3 | APPROVE |
| Checkpointing (R6b: step_* every 100k, best_aided) | CHANGES-REQUIRED: section 4 (decision 2) |
| warm_start across tracks | CHANGES-REQUIRED: today it refuses any env diff; section 6.1 |

## 9. Risks (metric that shows each)
- **Critic divergence or unlearning after the unfreeze**: critic loss jumping, Q vs MC check, sharp drop in det
  progress at the first evals.
- **Demo primacy (slow, demo-like driving)**: det top speed and the full-throttle share on straights vs R6b; sto mean
  stuck above 1.10 x QSS after the demos are overwritten (800k).
- **Alpha runaway**: alpha above 0.5 for more than 200k, or policy entropy far from -3. If seen, report it; do not
  freeze alpha mid-run.
- **Straight drift off track (Serraglio, 8 m wide)**: fail sites outside the windows; mean |e| on straights.
- **Det-policy fragility (A3's T2-straight failure)**: `det_n_flying` across evals; eligible-eval share.
- **Barcelona forgetting**: Barcelona det_fastest_s and sto_clean vs step 0 (84.51 s, about 19/20). Measured only.
- **Overfitting to bcn_f1_best**: matters only for the later setup test (a fixed fine-tune budget favours setups near
  the training one [P, driving_agent_sota.md]). Check it with a fine-tuned native control there.
- **Winner's curse on best**: the gap between the in-loop score and the fresh-seed re-eval.

## 10. OPEN for Ibrahim (with recommendation)
1. **Setup on Monza**: `bcn_f1_best` (recommended) or a Monza QSS-best setup.
   - For bcn_f1_best: only the track changes, so the transfer measurement stays clean. No new tooling (a Monza sweep
     needs a TRACKS entry and an OCP line). And it is the natural p0 for a held-out-track test: the setup agent must
     move a Barcelona setup toward Monza.
   - Against: it is probably over-downforced for Monza.
2. **Barcelona retention**:
   - none (recommended);
   - 1 of 4 envs driving Barcelona online (code change, about 25 % fewer Monza samples, a two-track driver);
   - Barcelona replay rows (not recommended: stale offline data).
3. **Clean-rate gate for "best"**: 7/10 (recommended); 5/10 for pure speed, 9/10 for reliability.
4. **Final replay_buffer.pkl** (1.3 GB): delete once you accept the run (recommended; the setup-test fine-tunes start
   from an empty buffer), or keep it in case you extend the run.

## 11. Needs web-researcher (only if Q2 is not "none")
- CLEAR (Rolnick et al., NeurIPS 2019): the replay mix of old and new data and the cloning terms it used to limit
  forgetting, and whether it applies to off-policy SAC.
- WSRL: the warm-up length used, relative to the buffer size. This would confirm 20k; it is not blocking.

## Ibrahim's decisions (27 Nov)
- Setup on Monza: bcn_f1_best (as R6b).
- Barcelona in training: none (all 4 envs on Monza); Barcelona eval every 250k only.
- Best rule clean bar: 7/10 clean stochastic laps, then fastest deterministic flying lap.
- Replay buffer: exactly one rolling resume buffer during the run; delete it once the run is accepted. Disk must stay small.
- Run on the Mac, start as soon as the code passes its smoke test.
