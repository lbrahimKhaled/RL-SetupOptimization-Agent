# A3 S0 + S1 (code only): coder report

Spec: `docs/specs/A3_single_track_final.md` §0, §2, §3, §8. Worktree `RL-SetupOptimization-Agent-a2`, branch
`a2-pilot`. Nothing in ocd_first_lap or ocd_first_lap-f1 was edited. D-1 / D-2 / D-3 were NOT launched. The only
simulator run was the S0 bit-identity job. Nothing was committed by me (see "Git state" below).

## S0: consolidation

**How.** `git ls-tree` of `actor-a1` minus `a2-pilot` gives 172 paths that exist only on actor-a1 (no path exists on
both sides with different content in this set, and none of them was ever deleted on the a2-pilot line). They were
brought in with `git checkout actor-a1 -- <paths>`. That is 168 paths: `rlsetup/critic/`, `rlsetup/actor/`,
`rlsetup/style/`, `data/tracks_extra/`, the C2-C4 / A1 scripts and tests, specs, results, research notes,
handoffs, the overnight report and the critic slides. Left out: `docs/handoff/AC0_preflight.md`, `AC1_management.md`,
`AC2_capture.md`, `AC3_actor.md`. These are Assetto Corsa notes from the older AC line, not critic/actor code;
a2-pilot has the newer AC code and docs, and two of the four contain temporary-folder paths. No shared file was
taken from actor-a1 (`rlsetup/driving`, `rlsetup/assetto`, `provenance.py`, docs). The one exception is
`data/qss_profile_Shanghai_p0.npz`, which Ibrahim approved rebuilding on 16 Nov (`docs/handoff/C2a_preexisting_test_fixes.md`).
That rebuild fixes `test_qss_profile.py::test_cached_file_matches_fresh_computation` with the `.pth` ocd_first_lap.

The C2 commit's small edits to shared files were ported by hand:
- `.gitignore`: `setup_data/` and `data/tracks_extra/raw/` (usernames never in git).
- `pyproject.toml`: the `dev = ["pandas"]` extra.
- `data/README.md`: the `tracks_extra/` row.
- `docs/PROJECT_CONTEXT.md`: Ibrahim's 16 Nov note. "Driver style vector" is no longer superseded for the setup
  critic, so it was removed from §12.
- `scripts/README.md`, `tests/README.md`: rows for C2-C4, A1, A2 and A3 S1.

Two brought-in docs named session scratch-folder paths. These were replaced by "one-off script(s), not kept":
`docs/specs/C2_review.md` line 11 and `docs/handoff/C2b_coder_report.md` lines 29 and 32.

**Path hack removed.**
- `rlsetup/a2/critic_link.py` now imports `..critic.*` directly. `attach()` is gone.
- `provenance()` records `critic_sources_digest` (sha256 over `rlsetup/critic` + `rlsetup/actor` sources) instead of
  the actor worktree's git state. The bundle paths (`CRITIC_BUNDLE`, `C3_DATA_DIR`) are unchanged.
- `config.ACTOR_WORKTREE` is deleted. The A1 delivery path is now `config.A1_PROPOSALS = REPO_ROOT/runs/actor_a1/...`,
  the same file through the worktree's `runs/` symlink.
- `actor2.py` and `scripts/a2_local_actor.py` use plain imports. `scripts/a2_round2.py` uses `C.A1_PROPOSALS`.
- Tests: `test_a2_pilot.py::test_critic_link_resolves_this_repo` asserts that `rlsetup.critic` resolves inside this
  repo and that `rlsetup.__path__` has a single entry. The actor-worktree skips were removed.

Not done in S0 (spec §8, docs part). The PROJECT_CONTEXT §4/§7/§11 refresh, the A2/A3 entries in DECISIONS.md and
retiring the worktrees are left to the lead. They need wording or decisions that are not code.

## S1: code for D-1 / D-2 / D-3 and the K* rule

New files: `rlsetup/a3/__init__.py`, `rlsetup/a3/s1.py`, `rlsetup/a3/kstar.py`, `scripts/a3_s1.py`,
`tests/test_a3_s1.py`.

Changed A2 code. The A2 path is unchanged when the new option is off; this is checked by the S0 bit-identity run below.
- `rlsetup/a2/config.py`: `SnapshotScoring` (window 990-1131 m, drift stride 10, approved by the architect) and
  `A2Config.scoring=None`. It is dropped from `to_dict()` when None, so every old job id and manifest hash is unchanged
  (tested on all 40 R6b specs).
- `rlsetup/a2/job.py`: `run_job` hands over to `run_scored` when `scoring` is set. `run_scored` drops the selection
  episode and keeps no snapshot. Per snapshot (step 0 = frozen for a no-fine-tune job) it runs:
  - the det 6-lap reporting episode, saved as `report_trace_<k>k.npz` with s, speed, e, track_position, track_width,
    actions;
  - window stats per timed lap: e min/max/mean, speed, minimum edge margin;
  - the 7-clean-in-30 stochastic label (asserts eval 7/30), in a fresh 1-lap env;
  - the mean-action drift from the source policy on a fixed state set. That set is every 10th observation of the
    frozen R6b det 1-lap on its native setup; its sha256 is logged per job and checked equal across jobs in `analyse`.

  The fine-tune logs `training_failures` (step, env, termination, s_track, progress) only when `scoring` is set.
- `rlsetup/a2/rescore.py`: `rescore_snapshot` (the D-1 job), `rescore_source` / `check_source` / `rescore_id`. The
  source result.json and both policy files are pinned by sha256. The policies are checked against the logged
  state-dict digests. The setup-table cache key and the reporting start must equal the source's. A reproduction check
  runs first: the kept snapshot's stored stochastic seed-0 lap is re-run in a fresh env and must be identical, or the
  job fails. Then the not-kept snapshot gets the 7-in-30 label in another fresh env. Its det episode is the stored
  candidate report, copied and not re-run.
- `scripts/a2_pilot.py`: `validate_job_id` and `cmd_job` accept `kind: rescore_snapshot`. Provenance also hashes
  `rlsetup/a3` and `scripts/a3_s1.py`. Scheduling, resume (`result.json` with a matching job id) and logs are the
  existing A2 runner.

**Manifests.** `scripts/a3_s1.py list|run d1 d2 d3` writes `<root>/lists/<diag>.json` once. It contains the specs,
`list_hash`, `manifest_sha256` = sha256(jobs + protocol) and the provenance. The protocol part holds the driver pins,
the source lists' hashes, the label rule, the D-2/D-3 grids and the window. Later calls only verify. A manifest with
another `list_hash` or `manifest_sha256`, or one edited so it no longer matches its own hash, is refused
(SystemExit). The paths are resolved, so a manifest is the same whichever checkout builds it. The driver is
R6b `best_aided.zip` and its saved config, which carries the throttle remap. Both are pinned by sha256 from
`a2_finalize/protocol.json` and asserted equal to the driver in all 40 source specs. Every job uses the single A2
config shared by those 40 jobs, with `scoring` added, and for D-2 `total_steps` 30k and checkpoints 5k..30k.

**Job counts** (dry-built into a scratch root, not under runs/):
| diag | jobs | content |
|---|---|---|
| d1 | 56 | 40 re-scores of the not-kept snapshot (33 at 20k, 7 at 10k) + 16 frozen scored jobs (15 setups + native) |
| d2 | 10 | native, lookup02, pert4, residual_actor, a1_median_seed0 x seeds 18, 19; 30k, scored every 5k |
| d3 | 6 | native, seeds 12-17, 20k, 10k and 20k scored |

**K* rule** (`rlsetup/a3/kstar.py` `RULE` v2, run by `a3_s1.py analyse`; amended after
`docs/handoff/A3_S1_architect_check.md` §3 and QA M1, (ii) = Ibrahim's option A):
- label(s, K) = mean over reliable seeds of mean7.
- clean rate = Σ n_clean / Σ attempts.
- ref(s) = the plateau: the mean of setup s's reliable seed labels at 25k and 30k (up to 4).
- K passes if:
  - (i) label(a1, K) − ref(a1) ≤ 0.05 s;
  - (ii) clean rate(s, K) ≥ frozen clean rate(s) − 0.10 on every D-2 setup, where "frozen" is the D-1 frozen job; a
    missing frozen rate fails;
  - (iii) Spearman(labels at K, ref) ≥ 0.8.
- K* = the smallest passing K in {10k, 20k}. None → "STOP".
- Diagnostics only: the a1_median argmin K, per-seed a1 K − ref, and the D-1 a1_median paired L20k − L10k.
- Gate at K* on D-3: σ_seed(native) ≤ 0.30 s and clean rate ≥ 0.85. This is the only absolute clean-rate floor.
- The rule, the reference and every threshold (`kstar.frozen_doc()`) are in `protocol_of` and therefore in each
  manifest's `manifest_sha256`.

The drift-state lap must end `lap_complete`, or the job fails. Its termination and the s [m] of each state are
logged.

`analyse` also prints D-1 (a)-(d) (with the D-3 native rows added), the D-2 lookup02 − pert4 gap by K, a trend table
(label, clean count, det laps, drift, window edge margin, training failures in the window), and new vs stored frozen
labels for the 5 setups that had one.

## How to run (sim-runner)
All commands are run from the a2 worktree, with `export PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:.`:
```
.venv/bin/python scripts/a3_s1.py list d1 d2 d3                       # freeze the 3 manifests (after the commit)
.venv/bin/python scripts/a3_s1.py run d1 --only 8585fa44a6e1 ed42fedbac89 --procs-max 2   # optional smoke, ~3 min
.venv/bin/python scripts/a3_s1.py run d2 d3 d1 --procs 8 --procs-max 8   # everything, longest jobs first; resumable
.venv/bin/python scripts/a3_s1.py status d1 d2 d3
.venv/bin/python scripts/a3_s1.py analyse                              # -> runs/a2_pilot/a3_s1/analysis/s1_analysis.json
```
The smoke ids are the first frozen job (native) and the first re-score (a2f a1_median s12, 20k), from the dry build.
Ids do not depend on the root or the provenance. Re-running `run` resumes. `--procs 8` keeps the cap at 8 even while
an `actor_a1.py` process is alive.

**Mac time estimate**, from the stored R6b walls (20k fine-tune 164-330 s, about 4-6 s per stochastic lap under load):
- D-2: about 10-14 process-min per job.
- D-3: about 5-8 per job.
- D-1: about 1.5-2 per job.
- Total ≈ 10 × 12 + 6 × 6.5 + 56 × 1.75 ≈ 260 process-min, so **≈ 35-50 min wall at 8 processes** (spec: ≈ 1.0 h).

## Tests
Commands: `PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:. .venv/bin/python -m pytest -q` (f1 car)
and `.venv/bin/python -m pytest -q` (the `.pth` ocd_first_lap). Both were run in the a2 worktree, which links to the
main repo's `.venv`.

- Before any change, f1: **1 failed, 896 passed, 20 skipped** (250 s). The failure was
  `test_qss_profile.py::test_cached_file_matches_fresh_computation`.
- After, f1: **1 failed, 1106 passed, 21 skipped** (403 s). The only failure is the same QSS cache-key test. It is
  pre-existing (R6_qa.md). The cached `data/qss_profile_Shanghai_p0.npz` key matches the `.pth` ocd_first_lap
  (3945634), not the f1 worktree (ee86683), so it cannot pass under both.
- After, default `.pth` path: **1081 passed, 32 skipped**, plus 1 failure in `test_d2_slow.py::test_mini_pipeline_resume_and_report`.
  That test failed with "refusing to resume: rlsetup commit 08730d6 != 4f69680": a commit landed on a2-pilot
  (22:23:33) while the test was running (22:23:35). Re-run alone: `test_d2_slow.py` + `test_qss_profile.py` **7 passed**
  (70 s).
- New: `tests/test_a3_s1.py` 21 tests. `test_a3_s1.py` + `test_a2_pilot.py` + `test_a2_round2.py` + `test_a2_local_actor.py`:
  **65 passed in 10.5 s** (f1).
- The new tests cover:
  - the K* rule on synthetic data: both pass → 10k; a1 still adapting; tolerance edge; clean-rate failure; ranking
    change; neither → STOP; unreliable seeds; gate; Spearman ties;
  - config round-trip, and that old job ids are unchanged on all 40 real specs;
  - the not-kept snapshot pinning and tamper detection;
  - D-1 / D-2 / D-3 builders and the runner's id validation (tampered → refused);
  - manifest freeze (unchanged / other hash / edited file);
  - resume through the real `a2_pilot.cmd_run` (only the job without a matching result is launched);
  - window stats and drift;
  - `run_scored` end to end with the simulator stubbed;
  - the D-1 analysis helpers, the real D-1 list counts (56) and the bit-identity comparer.
- Not tested against the simulator: `run_scored` and `rescore_snapshot` with real episodes (that would be a D-run). The
  optional smoke command below covers both in about 3 min.

- **After the pre-launch fixes**, f1: **1 failed, 1113 passed, 21 skipped** (306 s). The failure is the same known QSS
  cache-key test. `tests/test_a3_s1.py` now has 28 tests. The new ones cover:
  - the plateau reference: a noisy argmin no longer decides, a1 still adapting at 10k, a1 still improving → STOP;
  - option A, relative to the frozen clean rate, and a missing frozen rate failing (ii);
  - the rule and its thresholds changing `manifest_sha256`;
  - the drift lap `lap_complete` assert and the s alignment;
  - Spearman with ties vs scipy;
  - `rescore_snapshot` stubbed: success, plus refusing a non-reproducing lap, other tables, or another start.

## S0 bit-identity
Job `a2hold_a1_median_seed0_s15_ae268cbdf477` (r6b_holdout `references.json`; the cheapest hold-out job, 244 s
stored). It was re-run on the new code (after S0 and the S1 changes to job.py / config.py) with
`scripts/a2_pilot.py run --list runs/a2_pilot/a2_finalize/r6b_holdout/lists/references.json --only ae268cbdf477
--procs 1 --procs-max 1 --root runs/a2_pilot/a3_s0_bitid` (151 s wall).

Compared with `scripts/a3_s1.py compare --a <stored job dir> --b runs/a2_pilot/a3_s0_bitid/jobs/<same>`:
**BIT-IDENTICAL**. That covers all 31 result.json fields except wall-clock ones (frozen report, finetune record incl.
snapshot policy digests, candidates, kept step, report, stochastic laps, J), `policy_10k.pt` / `policy_20k.pt` byte
for byte, and every array of `report_trace.npz`. J = 84.50371831001193 s, kept 10k, 7/7 clean, as stored. The re-run's
provenance shows `critic_sources_digest` (no actor worktree).

## Departures from the spec / open points (for the architect)
1. **Frozen labels for all D-1 setups, not "the 8 that lack one".** The 40 jobs hold 15 distinct setups. Stored
   frozen labels exist for 5 (native probe, a1_median, lookup02, pert4, r3_prop02), so 11 lack one, not 8. They were
   also made by an unversioned script. D-1 therefore scores every setup plus native frozen with the same job code (16
   jobs, about 3 min wall). `analyse` prints new minus stored for the 5 as a reproducibility check.
2. **D-3 "plus D-1 re-scoring"** is done inside the D-3 jobs. Both snapshots are scored directly, with no selection
   episode, so no separate re-score job is needed.
3. **K* rule.** Amended per the architect check: plateau reference, and (ii) = option A. It runs on D-2 only and
   pools the clean rate per setup over seeds. With 5 setups the Spearman moves in steps of 0.1
   (ρ = 1 − Σd²/20), so ≥ 0.8 allows at most two adjacent rank swaps.
4. **Fixed state set for the drift**: every 10th observation of the frozen R6b det lap on the native setup. The
   stride was approved; the lap must be `lap_complete`.
5. **Edge clearance** = `evaluate.edge_margin` with the driver config's `car_half_width_m` (1.0 m), per timed lap on
   990-1131 m of Track.path s.
6. Each D-2 / D-3 / frozen job adds one native det lap (the drift states) and keeps the frozen report. That is about
   10 s per job.
7. A fine-tune with constant lr (lr_scale 0.01 of a constant schedule) is identical up to 20k whether it runs 20k or
   30k. So the D-2 10k / 20k snapshots are the 20k protocol's. This was reasoned from `StagedSAC._update_learning_rate`,
   not run.

## Git state
- The S0 path checkout and the S1 code are committed by the lead: `d017897` (critic and actor code from actor-a1,
  incl. the QSS npz and the two scratch-path doc fixes) and `7eec749` (path-hack removal, S1 diagnostics). The
  reviews are `ba1b2bd` and `46b43f5`.
- The pre-launch fixes are uncommitted in the working tree: `rlsetup/a3/kstar.py`, `rlsetup/a3/s1.py`,
  `rlsetup/a2/job.py`, `rlsetup/a2/config.py`, `scripts/a3_s1.py`, `tests/test_a3_s1.py` and this report.
- Run outputs (gitignored): `runs/a2_pilot/a3_s0_bitid/`, the S0 job. No `runs/a2_pilot/a3_s1/` exists yet, so the
  manifests are not frozen: `list` was not run after the fixes.
