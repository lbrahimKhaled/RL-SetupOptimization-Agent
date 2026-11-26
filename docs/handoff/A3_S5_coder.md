# A3 S5 coder report: pre-registered final evaluation (spec §7.1-§7.5)

Worktree `RL-SetupOptimization-Agent-a2`, branch `a2-pilot`. Nothing committed. ocd_first_lap untouched.
R = `/Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent/runs/a2_pilot`.

## Files
- `rlsetup/a3/s5.py` (new, pure numpy/scipy): S5-final entries and dedupe, the S5-curve map (through the existing
  `curves.handover_curve` / `curves.retest_setups` / `curves.retest_specs`), seed pairing, per-run points, N_bar
  (`curves.reach` / `curves.n_bar`, unchanged), method summary (share reached by n, median, ERT), the claim rule,
  §7.5 contrasts and gates, and `analyse()` for the whole analysis.
- `scripts/a3_s5.py` (new): `plan`, `run`, `status`, `analyse`, `--smoke`, `--qsscma-missing-pick`.
- `tests/test_a3_s5.py` (new): 12 tests, about 1 s, nothing driven.
- `curves.py`, `search.py`, `a3_search.py`: not changed. `curves.__doc__` is hashed into the S4 manifest as the
  reach rule, so it must stay byte-identical. `plan` checks this.

## How to run (lead)
```
cd /Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent-a2
export PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:.
.venv/bin/python scripts/a3_s5.py plan      [--qsscma-missing-pick none|qss-rank1]   # writes R/a3_s5, no job
.venv/bin/python scripts/a3_s5.py run --procs 8 --procs-max 8                         # resumable; same flag as plan
.venv/bin/python scripts/a3_s5.py status
.venv/bin/python scripts/a3_s5.py analyse   # -> R/a3_s5/analysis.json + analysis.txt (works on partial results)
```
I did not create `R/a3_s5`. Decide the QSS-CMA r4 point (below) first. The flag is part of the manifest hash, and a
written manifest is never overwritten.

## What plan does
- Sources:
  - rl, cmaes, turbo r0-4 come from `R/a3_s4b/state`.
  - qsscma r0-4 come from `R/a3_s4/state`.
  - Each run must be complete, and the sha256 of each `run.json` goes into the manifest.
- Rules are read from the hashed `a3_s4b/protocol.json` (section s4): bar 0.40, δ 0.15, claim 3, seeds, G grids,
  and the reach-rule text. Plan stops if:
  - the code constants or `curves.__doc__` differ from that section;
  - a3_s4 and a3_s4b differ in the s4 rules, batch1, base config, K*, driver, seed rule, dup_tol or QSS-CMA budget.
    They differ only in `methods`; I checked this.
  - the base config sha differs from S4;
  - z_rl.json or z_qss.json differ from the hashed prep.
- S5-final entries, in fixed order:
  1. references: native, lookup01, lookup02, pert4, residual_actor;
  2. zero-driven: z_rl, z_qss, a1_median;
  3. picks: rl, cmaes, turbo, qsscma × r;
  4. RL production per r.
  
  Dedupe is greedy: an entry within DUP_TOL 0.02 (p, L2) of an earlier setup becomes an alias of it (nearest).
- S5-curve: `curves.retest_setups` maps each H(m, r, n), n < last, onto an S5-final setup if it is within 0.02,
  else onto one curve setup per 0.02 cluster. The n = last point is the pick's S5-final setup. A point on a final
  setup reads that setup's 10 seeds. That is the cache sharing between the lists: the same (setup, seed) is never
  listed twice. Job ids that collide raise an error.
- Job config is `s1.scored_config(base, K*, (K*,))`, the same as the S4 `Env.cfg`.
  - Final jobs: group a3s5f, tag a3-s5-final, seeds 900-909.
  - Curve jobs: the existing `retest_specs` (a3s5c, a3-s5-curve), seeds 900-903.
- Output: `lists/s5_final.json` and `lists/s5_curve.json`, then `manifest.json`. Each is written by
  `s1.freeze_manifest` with A2 provenance plus the a3_s5.py sha. The manifest holds the rules, sources, entries,
  aliases, curve map, in-search hand-over labels and both list hashes. `run` re-builds the plan and verifies it
  against the stored manifest before any job, and stops on any difference.

## Real S5 size (plan run into a scratch root, not R/a3_s5)
- S5-final: 32 entries, 32 setups, 320 jobs:
  - 15 driven picks;
  - 4 QSS-CMA picks;
  - 5 RL production setups (distance to the pick: 0.35, 0.10, 0.10, 0.10, 0.10);
  - 3 zero-driven;
  - 5 references.
  
  No two finals fall within 0.02. The closest pair is 0.10 (rl r3 pick vs production).
- S5-curve: 29 setups × 4 seeds = 116 jobs.
  - 62 curve points use these 29 setups. 37 points fall on S5-final setups and cost nothing extra.
  - H(8) is lookup05 in repeats 0, 1, 2, 4 and lookup07 in repeat 3 (2 curve setups).
- **Total 436 jobs, about 4.0 h** at the S4 rate of 110 jobs/h with 8 processes (≈ 240 s/job). With
  `--qsscma-missing-pick qss-rank1` it is 446 jobs (+10), about 4.1 h.
- Re-planning the same root reproduced the manifest (`bedd34a1e069c0f1`), so the plan is deterministic. Re-planning
  with the other flag was refused ("exists with another list_hash"), as intended.

## QSS-CMA r4 "final None": why, and what is needed
- This is not lost state. By the §5 rule the pick is the best mean among the 4 batch-2 setups whose 2 labels are
  **both** reliable. An unreliable label has no number (A2 decision 0.1).
- In r4, every one of the 4 QSS-top setups has at least one unreliable label (< 7 clean in 30):

  | setup (QSS rank) | clean, seed 1 | clean, seed 2 |
  |---|---|---|
  | 93ca17 (1) | 3/30 | 1/30 |
  | 74661b (2) | 7/16 | 2/30 |
  | ec10f7 (3) | 7/28 | 0/30 |
  | 45d6a0 (4) | 3/30 | 7/9 |

  So the deterministic result of the rule is "no pick". `status` shows `final None` for that reason.
- Default (`--qsscma-missing-pick none`, the §5 rule):
  - r4 has no S5-final setup;
  - its n = 16 point has no setup, so B is false and N_bar(QSS-CMA, r4) = not reached;
  - the QSS-CMA contrast uses 4 repeats.
- Alternative (`qss-rank1`): S5 re-tests the QSS search's rank-1 point 93ca1702546f, recovered deterministically from
  the state. In search it drove 3/30 and 1/30 clean. The rule does not define this substitution; **Ibrahim's call.**
- The QSS-CMA picks of r0-r3 drove at about 88.5-88.8 s in search, about 2 s slower than lookup02. Clean rates are
  low (7/10 to 7/30).

## Smoke (run, R/a3_s5_smoke, 8 jobs)
- Scope: the same full plan, but only native and lookup02 on seeds 800-802, plus the first curve setup (lookup05)
  on 800-801. I kept these seeds outside 900-909 so that no S5 label is seen before the real run.
- `run --smoke` drove all 8 through the A2 scheduler: 8/8 ok, 223-279 s wall each, 8 in parallel, while the full
  pytest suite was also running. A second `run --smoke` launched nothing (resume and cache work).
- `analyse --smoke` output (excerpt): native 87.159 s (3/3 labelled, clean 0.95, det 2/3); lookup02 86.717 s (3/3,
  clean 0.78, det 0/3). The rl r0 n = 8 point (lookup05, 2 seeds) has g vs lookup02 = +0.149 s, CI
  [-0.48, 0.78], so it is not reached. g vs native = +0.636 s. Winner's curse = in-search 86.670 − fresh 86.557 =
  +0.113 s. Every other point is empty, as expected in a smoke.

## Tests
- `.venv/bin/python -m pytest -q tests/test_a3_s5.py`: 12 passed in 1.00 s.
- The full suite has one failure that does not involve this stage in each configuration:
  - **With `PYTHONPATH=<ocd_first_lap-f1>:.`:** 1 failed, 1163 passed, 21 skipped, 574 s (pytest competed with
    the smoke). The failure is `test_qss_profile.py::test_cached_file_matches_fresh_computation`: the cached Shanghai
    p0 profile key holds the `qss_lap.py` sha of ocd_first_lap main, and the f1 worktree's differs. The S3/S4 log in
    the scratchpad shows "1 deselected" for the same reason.
  - **Without PYTHONPATH (`.venv/bin/python -m pytest -q`):** 1 failed, 1138 passed, 32 skipped, 464 s. The failure
    is `test_a3_search.py::test_shared_batch1_reproduces_a2_lookups`: it needs the sf70h_f1 car ("unknown car
    'sf70h_f1'"), and tests/README says the A2/A3 tests need the f1 path. In the f1-path run it passes.

## Analysis contents (analysis.json; analysis.txt is a short table)
- **§7.3**, per run and n:
  - the setup and seed count;
  - g vs lookup02 and g vs native, paired by seed over the commonly labelled seeds: mean [s], %, sd, n, 95 % CI;
  - in-search label, fresh mean, and winner's curse (in-search − fresh).
  
  Per method and n: per-repeat g, median and mean (vs lookup02 and vs native), and the winner's-curse mean.
  The n = 0 markers are in `zero_driven`.
- **§7.4**:
  - B (curves.reach) for every point, and N_bar for every run ("reached and stays reached" on G_m).
  - Zero-driven B on 10 seeds for lookup01, a1_median, z_qss and z_rl. N*_RL(r) = 0 if Z_RL passes.
  - Per method: values, share reached by n, median (`> 48` / `> 16`), ERT.
  - Claims vs cmaes, turbo and qsscma with ≥ 3 of 5 (§0b (2)), with lower/higher/tie/undetermined counts and the
    one-sided sign-test p (ties dropped).
- **§7.5**:
  - Per final setup: mean, labelled count, pending count, unreliable (≥ 2 of 10 unlabelled), pooled clean rate,
    det full laps and mean (reported only).
  - Contrasts d_r = label(X) − label(RL pick) for cmaes, turbo, qsscma, native, pert4 and rl_production: per-repeat
    paired t (df 9), and a repeat-level t over d_r (df 4) with a two-sided CI and a one-sided 95 % lower bound.
  - Gate (a): matches if LB > −δ, beats if LB > 0. It requires all 5 d_r.
  - Gate (b): pooled g_r ≥ bar, CI lower end > 0 (df 4), and g_r ≥ bar in ≥ 3 of 5 repeats. An unreliable RL pick
    fails its repeat.
  - Success = (a) matches and (b).

## Open points (§7 does not define these; I settled none of them)
1. QSS-CMA r4 has no pick (above). `none` follows the rule; `qss-rank1` is the alternative. Ibrahim decides.
2. Unreliable picks inside (a) and the pooled (b) mean. §7.5 only says "an unreliable RL pick fails its repeat",
   which I applied to the 3-of-5 count. Otherwise d_r and g_r are computed over the labelled pairs and flagged
   (`reliable`, `all_reliable`, `all_picks_reliable`). If an S5 pick turns out unreliable, someone has to decide how
   it enters the pooled numbers.
3. Censored comparisons. RL N in 24-48 vs QSS-CMA "> 16" (and RL "> 48" vs QSS-CMA "> 16") cannot be ordered. They
   are counted as `undetermined`, neither win nor loss; only definite wins count toward the 3 of 5. For QSS-CMA, ERT
   charges runs that never reach 16 (its total driven use), not the literal "48".
4. The two-level bootstrap (§7.5 sensitivity) is not implemented: the resample count and RNG seed are not specified.
5. The §7.3 plots are not drawn. analysis.json holds every series they need.
6. Local random search was dropped in S4 (§0b (5)), so it does not appear in the §7.5 "reported" contrasts.
7. The claim count is Ibrahim's 3-of-5 from §0b (2) (`claim_min_repeats` = 3 in the manifest), not the 4-of-5 /
   none-higher text in §7.4. The (b) 3-of-5 count (`s5.B_MIN_REPEATS` = 3) comes from the §7.5 text; it is not a
   separate number in the S4 manifest.
8. Dedupe among S5-final setups: §7.2 states the 0.02 rule for curve setups. I applied the same greedy rule to the
   finals. It changes nothing in the real plan (closest pair 0.10).
9. Smoke seeds 800-802 were my choice, made to avoid peeking at S5 seeds.

## Determinism and robustness
- The plan is a pure function of the S4 states, prep files, critic and code. The critic q1 annotation is in the
  specs, and re-planning matched it.
- Jobs are bit-identical given (setup, seed) (A2 A4/B18). I did not re-check this here.
- Retry: a job counts as failed after 2 `end` events with ok false in launch_log.jsonl. Such jobs are never
  relaunched, including on later resumes, and they read as unlabelled. Killing the scheduler leaves no end event,
  so an interrupted job is not counted as a failure.
