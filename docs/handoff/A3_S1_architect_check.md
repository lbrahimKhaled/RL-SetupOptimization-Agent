# A3 S1: architect check of the coder's departures (25 Nov 2026)

Scope: `docs/handoff/A3_S0_S1_coder.md`, `rlsetup/a3/kstar.py`, `rlsetup/a3/s1.py`, `rlsetup/a2/job.py` (run_scored,
finetune, drift_state_set), `rlsetup/a2/config.py`, `rlsetup/driving/agent.py` (_update_learning_rate), worktree
`RL-SetupOptimization-Agent-a2`. Labels: [F] formulation/Ibrahim, [C] code/data checked here, [J] judgement.

## Verdicts
| # | item | verdict |
|---|---|---|
| 1 | Frozen labels for all 15 setups + native | APPROVE |
| 2 | D-3 scores both snapshots in its own jobs | APPROVE |
| 3 | K* rule reading | CHANGES-REQUIRED (i) and (iii) reference; (ii) threshold is for Ibrahim to decide |
| 4 | Drift state set, stride 10 | APPROVE (drop the PLACEHOLDER), plus one assert |
| 5 | Before launch | CHANGES-REQUIRED: freeze the K* rule in the manifest, the drift-lap assert, the smoke first |
| 7 (coder note) | 10k/20k of a 30k run = the 20k protocol | APPROVE (confirmed from code/config) |

## 1. Frozen labels for all setups: APPROVE
[J] Better than the spec: one versioned code path, the same eval seeds (stochastic_seed0 = 0, [C]) and the same
7-in-30 rule for every L_0. The 5 stored labels were made with an unversioned script and a "first 7 of seeds 0-6/8"
rule (spec §1), so a small new-minus-stored difference is expected. Use the new labels for (c). Show the stored ones
only as the reproducibility check, and do not mix them.

## 2. D-3 scores both snapshots inside its jobs: APPROVE
[C] `finetune` calls `model.set_random_seed(seed)` after the drift lap and the frozen report. Both are deterministic
episodes; torch is seeded only in stochastic laps. So the extra episodes do not change the fine-tune, and D-3 seed s
equals what the A2 path would train. Stochastic labels use eval seeds 0,1,... per snapshot in a fresh env
(common random numbers across K and setups). This is the same quantity as the D-1 re-score, without a
selection episode. Nothing more is needed.

## 3. K* rule: CHANGES-REQUIRED
Accepted as read: the rule runs on D-2 only; clean rate pooled per setup over seeds as Σn_clean/Σattempts (the MLE
under the stop-at-7 rule; unreliable seeds counted as n_clean/30); the Spearman step size note (5 setups, ≥ 0.8 = at
most two adjacent swaps).

(a) "Best K" as the a1_median argmin over 6 grid points. **Change.**
- [C] Stored R6b σ_seed of mean7: a1_median 0.13 s, residual 0.12, direction_1p20 0.16, lookup02 0.30,
  pert4 0.33 (6 or fewer seeds, kept snapshot). A 2-seed D-2 mean has σ ≈ 0.10 s for a1.
- [J] The minimum of 6 noisy points sits about 1σ below the true level (winner's curse). So (i) with 0.05 s fails
  for both 10k and 20k most of the time, even with no trend, unless 10k or 20k happens to be the argmin. Then
  K* is decided by noise or the rule ends in STOP. Also, if K_best ∈ {10k, 20k}, (iii) gives ρ = 1 by
  construction (kstar.py line `1.0 if k == k_best`).
- **Fix.** Reference = the plateau. ref(s) = mean of setup s's labels at 25k and 30k over both seeds (4 labels).
  - (i): label(a1, K) − ref(a1) ≤ 0.05 s.
  - (iii): Spearman(setup labels at K, ref(s)) ≥ 0.8.
  - Remove `k_best` and the `k == k_best` special case. Keep `a1_argmin_k` only as a printed diagnostic.
  - Also print the paired-by-seed a1 differences (K − ref, per seed) and the D-1 a1_median paired L20k − L10k over
    seeds 12–17. These are report-only.
  - If a1 is still improving at 25–30k, both candidates fail and STOP is the correct outcome.

(b) (ii) clean rate ≥ 0.85 on every D-2 setup. **Ibrahim decides, before launch.**
- [C] At the kept snapshots (the det-selected, more favourable ones) the stored clean rates are: pert4 42/57 = 0.74
  (10k only: 21/29 = 0.72), lookup02 at 10k 35/45 = 0.78, a1_median at 10k 21/27 = 0.78, residual 1.0. The frozen
  native rate is 7/8.
- [J] (ii) as written will very likely fail for both K on pert4, and probably lookup02. Fine-tune length does not
  fix this. It is a setup-level reliability limit of R6b (the 4,100 m and 850 m stochastic failures). The rule
  would STOP for a reason that K cannot change.
- Options:
  - A (recommended): K must not cost reliability. For every D-2 setup, clean rate(s, K) ≥ clean rate(s, frozen,
    D-1) − 0.10. The absolute floor stays in the S1 gate: native ≥ 0.85 in D-3.
  - B: an absolute per-setup floor of 0.70 and a pooled floor of 0.80 over the D-2 setups.
  - C: keep 0.85 and accept a probable STOP.
- This is a change to the approved pre-registered rule, so Ibrahim picks it. Only `kstar.py` changes, not the
  job lists.

## 4. Drift state set: APPROVE stride 10
- [C] action_repeat 2 gives a 0.04 s decision (25 Hz). An 87 s lap plus run-in is ≈ 2,200 decisions, so stride 10
  gives ≈ 220 states 0.4 s (≈ 20–30 m) apart. That is enough to cover every corner. Neighbouring 25 Hz states are
  nearly duplicates, so a smaller stride adds no information. Fix `drift_every = 10` and remove the PLACEHOLDER tag.
- **Required.** Assert that the drift lap is `lap_complete`, and log its termination. The frozen native det 6-lap
  report went off track at 3,967 m, so a truncated lap would quietly give a partial state set. The same sha256 in
  every job does not catch that.
- Optional and cheap: store the s [m] of each drift state, so `analyse` can also report the drift on 990–1,131 m.
- Note: the drift is measured on tanh(μ), before the throttle remap. That is fine as a policy-change measure.

## 7 (coder's note). Constant lr: APPROVE
[C] The R6b config has `agent.learning_rate = 0.0003` (a float, so the SB3 schedule is constant). `lr_decay` is a
training callback that the fine-tune does not install. `StagedSAC._update_learning_rate` uses
`lr_schedule(progress_remaining)`, which is constant here, × lr_scale. The snapshot callback fires in `_on_step`
before the next train(). So the 10k and 20k snapshots of a 30k run equal those of a 20k run with the same seed.
Hence D-2 seeds 18/19 at 10k/20k can be pooled with D-1/D-3 under "the 20k protocol".

## 5. Must change before launch
1. Apply the 3(a) fix, and Ibrahim's choice for 3(b), in `kstar.py`, with tests for the plateau reference.
2. Put the K* rule in the manifest. `protocol_of` hashes `LABEL_RULE` but not `kstar.RULE` or the thresholds, so the
   rule is not frozen with the data. Add `{'kstar_rule': kstar.RULE, thresholds, 'reference': 'mean(25k,30k)'}`
   to `protocol_of`. The manifests are not frozen yet, so the hash change costs nothing.
3. Add the drift-lap `lap_complete` assert (item 4).
4. Commit, then `list`, then the 2-job smoke (`8585fa44a6e1`, `ed42fedbac89`) before the full run.
   `run_scored` and `rescore_snapshot` have not run against the simulator yet.
Nothing else blocks. Job counts (56/10/6) and the ~40 min estimate are consistent with the stored walls.

## Risks to watch
- The S1 gate σ_seed(native) ≤ 0.30 s is close to the stored lookup02 and pert4 σ (0.30 and 0.33). Native may be
  lower, but read D-3 σ with its n = 6 CI.
- Stored seed 13 at 20k was the fastest for both lookup02 (86.09) and pert4 (85.64). A seed × K interaction would
  show up in D-1 (a) as a wide paired-difference spread. Report the per-seed values, not only the mean.
- Labels average clean laps only, so a less reliable setup is not penalised in seconds. Watch the clean-rate column
  next to every label gap.
