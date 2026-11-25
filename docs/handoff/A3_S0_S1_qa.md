# A3 S0 + S1 (code): QA review (25 Nov 2026)

Scope: commits `d017897` (S0 path checkout) and `7eec749` (path-hack removal, S1 code), read at HEAD `ba1b2bd`
(adds only `docs/handoff/A3_S1_architect_check.md`). Spec `docs/specs/A3_single_track_final.md` §0, §0b, §3, §8.
Coder report `docs/handoff/A3_S0_S1_coder.md`. No D-1 / D-2 / D-3 job and no smoke job was launched. The only
writes were throwaway scripts and a dry manifest build in a session scratch folder, plus this file.
Tags: **[V]** verified by running code or reading the stored files; **[R]** verified by reading source only;
**[S]** suspected / model-based.

## Verdict
**NO-GO at `ba1b2bd`. GO after the four pre-launch items below are done.** I found no correctness bug in the S0
consolidation, the A2 path, the scored-job path, the D-1 re-score or the manifest/resume code. What blocks the
launch is the K* rule: it cannot decide anything on this data, and it is not frozen with the manifests. The
architect check found the same and requires the same fixes. My Monte-Carlo numbers (finding M1) should go to
Ibrahim with the (ii) choice.

Pre-launch, in this order (the manifests freeze at the first `list`/`run`, so items 1-3 must land first):
1. Ibrahim's choice for (ii), plus the architect's plateau reference for (i)/(iii), in `kstar.py`, with tests (M1).
2. `kstar.RULE`, the thresholds and the reference definition added to `s1.protocol_of` (M2).
3. A `lap_complete` assert on the drift-state lap (M3).
4. Commit, then `list d1 d2 d3`, then the 2-job smoke (`8585fa44a6e1`, `ed42fedbac89`), then the full run.

## Findings

### BLOCKER
None in the code paths reviewed.

### MAJOR
**M1. The K* rule as implemented decides by noise (`rlsetup/a3/kstar.py:81-94`).** [V by simulation; S for the noise model]
- What I did: a Monte Carlo that feeds synthetic D-2 rows through `kstar.decide`. The labels have no true trend in K.
  Noise per seed is about 0.2 s, with within-seed correlation across K of 0 or 0.5. Clean probabilities per setup
  come from the stored R6b kept snapshots: native 7/8, lookup02 42/52, pert4 42/57, residual 1.0, a1 42/49. The
  pooled rate over all 40 jobs is 280/325 = 0.86.
- Rule as coded, R6b clean rates: STOP in **99 %** of draws. (ii) fails for each K in 97-98 % of draws.
- Rule as coded, every clean probability set to 1.0: STOP in **51 %**. (i) fails for each K in about 70 %. That is
  the winner's curse of taking the argmin over 6 noisy grid points with a 0.05 s tolerance.
- If K_best is 10k or 20k, (iii) passes by construction (`rho = 1.0 if k == k_best`, line 90).
- The architect's plateau fix, under the same model (per-setup σ_seed 0.12-0.33 s from the stored data, ρ = 0.5),
  with no trend:
  - with (ii) as Option A (clean rate ≥ frozen D-1 rate − 0.10): STOP **75 %**. (ii) fails 73-75 %, because the
    reference is one 7-in-30 draw per setup and the condition must hold on all 5 setups;
  - with Option B (per setup ≥ 0.70, pooled ≥ 0.80): STOP **40 %**;
  - with 0.85 kept: STOP **97 %**.
  - Per K, (i) fails 27 % and (iii) fails 22-24 %. (i) catches a real +0.15 s a1 gap at 10k in 91 % of draws.
- Why it matters: S1's only decision output is K*. As written, it will almost surely be "STOP", whatever the data.
- Fix: the architect's 3(a). For (ii), Ibrahim should see these numbers before he chooses. One option for the
  architect, not a pick: judge (ii) on the paired 10k vs 20k clean rates of the 46 D-1 + D-3 jobs, which have
  both snapshots labelled. That gives far more power than 2 seeds × 5 setups.
- Add tests for the new reference: plateau equal to 10k (passes), a1 still improving (fails), and a K_best
  special case that is no longer possible.

**M2. The K* rule is not hashed with the data (`rlsetup/a3/s1.py:145-153`).** [R]
- `protocol_of` freezes `LABEL_RULE`, the grids and the window. It does not freeze `kstar.RULE`, `TOL_A1_S`,
  `MIN_CLEAN_RATE`, `MIN_SPEARMAN` or the gate constants.
- `kstar.py`'s sha256 appears only in the manifest's `provenance`, which is not part of `manifest_sha256`. So the
  rule can change after the data exist without any refusal.
- Fix: add `{'kstar_rule': kstar.RULE, 'thresholds': {...}, 'reference': ..., 'gate': {...}}` to `protocol_of`
  before the first `list`. After that, `freeze_manifest` would refuse the change, which is correct behaviour.

**M3. The drift-state lap is not checked (`rlsetup/a2/job.py:364-372`).** [R]
- `drift_state_set` keeps `rp.observations[::10]` whatever the episode termination was. A crashed lap gives a
  short state set. It would still have the same sha256 in every job, so the `analyse` digest check cannot catch it.
- Fix: as the architect requires, `assert rep['termination'] == 'lap_complete'` (or the env's equivalent) and log
  the termination and `n`. Optionally store `s` per state.

### MINOR
- **m1** `tests/test_a3_s1.py:114` `test_spearman_ties_and_small_n` contains no tie case. [V] I checked
  `kstar.spearman` against `scipy.stats.spearmanr` on 2,000 random integer vectors with ties: the largest
  difference was 1.1e-16. Add `assert isclose(kstar.spearman([1, 1, 2, 3], [1, 2, 2, 3]), spearmanr(...).statistic)`.
- **m2** No test covers `rescore.rescore_snapshot` (`rlsetup/a2/rescore.py:113`), even with stubs. Add a stubbed
  test: (a) the stored first stochastic episode differs from the re-run, so it raises "does not reproduce";
  (b) `ctx.report_start` differs, so it raises; (c) the table `cache_key` differs, so it raises; (d) on success,
  `label`, `report_stored` and `repro_check.identical` are written. The 2-job smoke covers the real path once.
- **m3** The training-failure log (`job.py:208-214`) is tested only through a stubbed `finetune`. [R] The info keys
  `s_track` and `progress_m` do exist on every step (`rlsetup/driving/env.py:765-769`). Test: drive
  `Snap._on_step` with `locals = {'infos': [{'termination': 'off_track', 's_track': 1060., 'progress_m': 5.}],
  'dones': [True]}` and assert the record.
- **m4** `cmd_status` and `results_of` (`scripts/a3_s1.py:97,111`) read the manifests without re-checking
  `manifest_sha256`. Only `run` verifies. Low risk. Also, `status` prints labels per step, so nobody should run it
  on d2 before M1/M2 are frozen (pre-registration).
- **m5** `kstar.labels` (line 59) averages over the reliable seeds only, so a setup with one unreliable seed gets a
  one-seed label. This is harmless under 0.85, Option A and Option B, because one unreliable seed already fails
  (ii): pooled ≤ 13/37. Keep it that way if (ii) is redefined.
- **m6** `tests/test_d2_slow.py:35` fails whenever a commit lands on the branch during the run ("refusing to
  resume: code differs"). It happened to the coder, and to me: `ba1b2bd` was committed at 22:35:26 during my
  full run. Run alone it gives 2 passed. This was there before S0/S1. Do not commit while the suite runs.
- **m7** The "Git state" section of the coder report is stale. It names commit `1adbeff` and an uncommitted
  working tree. History is now `d017897` / `7eec749`, and the two scratch-path doc fixes are inside `d017897`.
- **m8** (pre-existing, not from S0/S1) The round-1 R5 lists (`runs/a2_pilot/lists/c0.json`,
  `smoke/lists/c0.json`) do not round-trip through `config_from_dict`, because they predate
  `sto_until_clean` / `sto_max`. R5 job ids are not re-validated by `validate_job_id`. Nothing in A3 rebuilds them.

## What was verified

**S0 (path checkout, `d017897`).** [V]
- `3e14fd6..d017897`: 169 files added, 2 modified (`data/qss_profile_Shanghai_p0.npz` and the A3 spec).
- Only one path that existed on both sides with different content was taken from actor-a1: the npz. None of the
  other 53 differing shared files was touched.
- No added path had been deleted on the a2 line.
- Left out, as reported: the 4 AC handoff docs.
- `rlsetup/critic`, `rlsetup/actor` and `rlsetup/style` are byte-identical to the actor worktree (clean at
  `185927c`).
- In `7eec749`, the edits to shared files (`.gitignore`, `pyproject.toml`, `data/README.md`,
  `docs/PROJECT_CONTEXT.md`) only add lines. For the last three, the result equals actor-a1's blob, so no a2
  content was lost.
- No reference to the actor worktree, `ACTOR_WORKTREE` or `attach()` remains in `rlsetup/`, `scripts/` or
  `tests/`. `rlsetup.__path__` has one entry.
- `A1_PROPOSALS` resolves through the `runs/` symlink to a file with the same sha256 as the old actor-worktree path.
- No AI-assistant or temporary-folder trace in the diffs or messages.

**QSS cache npz.** [V]
- `v` is identical (2,696 points, 133.916 s).
- Only `key.ocd_lap_sources_sha256` changed (backend, handling, manoeuvres, powertrain, qss_lap, rig), plus the
  provenance. The new provenance records `.pth` ocd_first_lap `3945634`, clean.
- A live `cache_key` matches under the `.pth` path and does not match under `ocd_first_lap-f1` (`ee86683`). That
  is exactly the known `test_cached_file_matches_fresh_computation` failure. Both ocd_first_lap trees are clean
  (`git status`).

**Bit-identity (S0 gate).** [V] I compared independently of `a3_s1.py compare`:
`a2_finalize/r6b_holdout/jobs/a2hold_a1_median_seed0_s15_ae268cbdf477` against `a3_s0_bitid/jobs/<same>`.
- `result.json`: 32 keys on both sides. All leaves are identical except the 18 `wall_s` leaves.
- `policy_10k.pt`, `policy_20k.pt` and `report_trace.npz` are byte-identical.
- J = 84.50371831001193 s, kept 10k, 7/7 clean.
- `config.json` differs only in the runner's `argv` / `lists`.
- The re-run's recorded source sha256s equal HEAD for every `rlsetup/a2/*.py`, every `rlsetup/a3/*.py`,
  `scripts/a2_pilot.py` and `scripts/a2_round2.py`. Only `scripts/a3_s1.py` changed afterwards, and it is not on
  the job path.
- This covers `scoring=None` only. `run_scored` and `rescore_snapshot` have not met the simulator yet (smoke).

**Old ids and configs.** [V]
- All 202 specs in the 20 stored A2 lists pass `validate_job_id` at HEAD. Every list hash matches.
- The R6b configs round-trip exactly.
- `A2Config().to_dict()` has no `scoring` key.

**S1 lists, from a dry `list d1 d2 d3` into a scratch root.** [V]
- d1: 56 jobs.
  - 40 re-scores: 33 at 20k and 7 at 10k. None is at the kept step. All use the source's own config, without
    `scoring`.
  - 16 frozen scored jobs: 15 setups + native, seed 0, no fine-tune.
- d2: 10 jobs, the 5 spec setups × seeds 18 and 19, 30k, checkpoints 5k-30k.
- d3: 6 jobs, native, seeds 12-17, the base config plus `scoring` only.
- The driver pins in `protocol.json` match the sha256 of `best_aided.zip` and its config on disk. The same pin is
  asserted on all 40 sources.
- Label = 7 clean in ≤ 30: `run_scored` and `rescore_snapshot` refuse any other eval config.

**Spec §3 conformance.** [R]
- D-1 (a)-(d), D-2 logs (trace, window e / speed / edge margin, training failures, drift) and D-3 are all
  present. Rule items 3 and 4 hold: no selection episode in scored jobs; K = 0 is a diagnostic only.
- The coder's readings, all confirmed:
  - "best K" = a1 argmin over the D-2 grid (line 82);
  - the rule runs on D-2 only;
  - clean rate pooled per setup as Σn_clean/Σattempts;
  - drift stride 10, marked PLACEHOLDER.
- The first reading is the cause of M1 (i). The architect has since approved stride 10.

**Constant learning rate (coder note 7).** [V/R]
- The R6b checkpoint gives `lr_schedule(1) = lr_schedule(0) = 3e-4`, and `actor_lr` is 1e-4.
- `_current_progress_remaining` is used only in `agent.py:98`.
- So the 10k/20k snapshots of a 30k run equal the 20k protocol's. I reasoned this and evaluated the schedule; I did
  not run a fine-tune.

**Manifest and resume.** [V]
- On a second call the manifest is kept. Another list hash, another `manifest_sha256`, or a file edited against
  its own hash each give SystemExit (tested). Paths are resolved.
- Resume goes through the real `a2_pilot.cmd_run`: only a job without a matching `result.json` is launched.
- Re-score sources are pinned by the sha256 of `result.json` and of both policy files, plus the state-dict
  digests, and re-checked at run time.

**Numerical paths.** [V/R]
- NaN labels propagate to failed criteria, not to crashes. With a1 unreliable at every K, the rule returns STOP
  (checked).
- Spearman with fewer than 3 points or constant input gives NaN, so the criterion fails.
- The gate needs at least 2 reliable seeds.
- `window_stats` uses nan-aware reductions.

## Tests (real output)
- `PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python -m pytest -q tests/test_a3_s1.py tests/test_a2_pilot.py
  tests/test_a2_round2.py`: **63 passed in 6.22 s**.
- Full suite, same PYTHONPATH: **2 failed, 1105 passed, 21 skipped in 316.81 s**.
  - `test_qss_profile.py::test_cached_file_matches_fresh_computation`: the known cache-key mismatch, f1 tree
    versus the `.pth` key.
  - `test_d2_slow.py::test_mini_pipeline_resume_and_report`: commit `ba1b2bd` landed during the run (m6). Re-run
    alone: **2 passed in 58 s**.
