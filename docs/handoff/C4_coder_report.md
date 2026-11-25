# C4 coder report: cleaned critic data and retrained critics

Spec: `docs/specs/C4_clean_data.md` with the binding review `docs/specs/C4_review.md` (A1–A13). Worktree branch
`actor-a1`. Nothing committed by the coder.

## Status (updated as work proceeds)
- Cleaning script, builds and tests: done.
- Sample weights in the C3 training path: done. The default path is bit-identical to the old code; this was checked
  on a tiny case, old code against new.
- C4 training: launched 08:52:16 UTC (23 Nov), 190 jobs on 8 workers; done 09:33 UTC (ETA at launch was 09:50).
- Guard-off placebo, C3 eval per sub-run, C4 report, TD3 test (CLEAN_TT, plus CLEAN_ALL as a diagnostic): done.
- Results: `docs/results/critic_c4.md`. Report data: `runs/critic_c4/train_20261123_085216Z/c4_report.json`.
- Outcome:
  - no measurable change vs OLD on either model;
  - CLEAN_TT and CLEAN_ALL tie, so CLEAN_TT is adopted (frozen rule);
  - no CLEAN_TT model passes the TD3 floor (placebo = real), so the within-build model choice is open for Ibrahim.

## Code
- `rlsetup/critic/c4_clean.py`: rules K1–K4 as pure functions, the per-fold session σ and the weights (A5).
- `rlsetup/critic/c4_config.py`: the pre-registered decision rule (A9, with Ibrahim's tie rule: CLEAN_TT), the OLD
  runs and the T2 sweep.
- `scripts/critic_c4_clean.py`: reads the C3 build read-only and writes four builds plus `clean_log.json/.txt`.
  - CLEAN_TT and CLEAN_ALL are the candidates.
  - CLEAN_TT_BESTN is the A2 sensitivity build.
  - CLEAN_TT_SEED2 is the A4 seed check.
- Sample weights:
  - `rlsetup/critic/train.py` gains `row_weights` and `wmean`. They are applied in `refit_nuisance`,
    `refit_nuisance_ft` and `fit_bcn_head`.
  - `rlsetup/critic/c3_train.py`: `pretrain_twins` and `finetune_twins` apply them to the loss, the inner
    validation (A6), the ridge init and the head centring.
  - `rlsetup/critic/ridge.py`: the nuisance-only comparator.
  - The weights are read from `d.sample_weight`. When it is unset, every C3 path is unchanged.
- `scripts/critic_c4.py train`:
  - runs the C3 job code (`critic_c3.run_job`) per build and trial in one pool of 8 workers;
  - sets the per-fold session weights for CLEAN_ALL;
  - writes the read-only `decision_rule.json` and the C3 bars before any job runs;
  - asserts the A7 fold check.
- `scripts/critic_c4.py guardoff --run DIR`: the A11 guard-off placebo (diagnostic). Same seeds and permutation as
  the placebo job, guard off; F_person r0; every non-check sub-run plus OLD T0/T2.
- `scripts/critic_c4_report.py` (`critic_c4.py report --run DIR [--td3 DIRS]`): A8 common test, OLD-defined TT test,
  A9 contrasts and adoption, A2/A4 checks, A11 placebo, per-game pair accuracy, residual SD per session (A12),
  per-fold σ spread (A5 risk), TD3 floor reports. Writes `c4_report.json`.
- `scripts/critic_c4.py`: `_load` accepts a build without the C4 arrays (OLD, unweighted).
- `scripts/critic_c3_td3.py`: new `--data`, `--out`, `--session-weights` (per-half session weights for CLEAN_ALL;
  the referees stay unweighted). `scripts/critic_c3_eval.py` reads the run's own `data_path`.
- Tests:
  - `tests/test_c4_report.py`: verdicts, adoption with the tie rule, pair averaging over salts.
  - `tests/test_c4_clean.py`: the rules on synthetic rows, plus the invariants of the written build against its
    parent;
  - `tests/test_c4_weights.py`: all-ones weights are bit-identical to no weights; uneven weights change the fit.

## How to run
```
.venv/bin/python scripts/critic_c4_clean.py                     # -> runs/critic_c4/data/<stamp>/
.venv/bin/python scripts/critic_c4.py train --c4-data runs/critic_c4/data/<stamp> --workers 8 [--smoke] [--resume DIR]
```

## Tests
`.venv/bin/python -m pytest -q tests/test_c3_*.py tests/test_c4_*.py tests/test_actor_*.py tests/test_c2b*.py`
→ 123 passed in 43.93 s (23 Nov, 08:51 UTC); 126 passed in 43.59 s (09:40 UTC, with `test_c4_report.py`).

## Builds (data `20261123_084623Z`)
| Build | Rows | Persons | TT pairs (all games) | Role |
|---|---|---|---|---|
| OLD (C3) | 21,867 | 2,939 | 557 | baseline |
| CLEAN_TT | 5,520 | 1,527 | 435 | candidate |
| CLEAN_ALL | 17,623 | 2,556 | 435 (2,397 all sessions) | candidate |
| CLEAN_TT_BESTN | 5,512 | 1,522 | 433 | A2 only |
| CLEAN_TT_SEED2 | 5,516 | 1,543 | 434 | A4 only |

## Launch log (UTC, 23 Nov 2026)
| Time | Event |
|---|---|
| 08:46 | Cleaned builds written (`runs/critic_c4/data/20261123_084623Z`). An earlier build at 08:45 was deleted (code change in the log writer only). |
| 08:51 | Smoke: 10 jobs (F_person r0 fold 0, main and placebo, every build and trial), 17 s wall, all passed. A7 fold check passed. |
| 08:52:16 | Full training launched: 190 jobs, 8 workers, `runs/critic_c4/train_20261123_085216Z`. |
| 09:33:11 | Training done: 190/190 jobs, 2,444 s wall, no errors. |
| 09:34 | Guard-off placebo, first try: the OLD jobs failed (`_load` expected the C4 arrays in the C3 build). Fixed: OLD loads without them (unweighted). Rerun of all 30 jobs. |
| 09:36:20 | Guard-off placebo done: 30 jobs (6 models x 5 folds, F_person r0). |
| 09:36:46 | C3 eval (`critic_c3_eval.py --no-extras`, T2 with `--t0`) on the four main sub-runs: complete, 0 missing jobs. |
| 09:36:51 | C4 report: adoption = CLEAN_TT (tie on both models). |
| 09:37 | TD3 test smoke on CLEAN_TT (T0\|E, T2\|E, placebo\|E): passed. |
| 09:38 | TD3 full run first try with 8 workers refused by the script (cap 4); relaunched with 4 workers at 09:40, `runs/critic_c4/td3_20261123_093747Z`. |
| 09:42 | TD3 test CLEAN_TT done: no winner (floor fails for T0 and T2; placebo gains as much). |
| 09:43 | TD3 test CLEAN_ALL (diagnostic, session weights): smoke passed, full run `runs/critic_c4/td3_20261123_094331Z`; done 09:52, no winner. |
| 09:53 | C4 report rerun with both TD3 runs. |

## Deviations and choices the spec leaves open
1. **K2 representative.** The lap nearest the median represents the group; ties go to the earlier date, then unknown
   dates, then the lower parent row. `lap_s` in the build is the K2 lap (the median). The representative's own lap is
   kept in `c4_lap_rep_s`.
2. **K1 ties** keep the row with an exact telemetry lap, then the lower row.
3. **K3 counts after K2.** K3 is applied after K2 (the spec order). Its counts are therefore 1,069 kept within-driver
   rows and 797 drawn rows. The review's 746 + 457 and the spec's 914 were counted on the build before K1/K2. The
   preset list (49 setups, 4,917 parent rows) is defined on the parent build, as A3 says.
4. **K3 cap draw.** Whole (driver, preset, layout) groups are taken in a seeded order. A group is kept if it still fits
   under 5 rows; otherwise it is skipped and the next group is tried.
5. **Hard cut** (≥ 0.92 × real pole) is re-checked on the K2 lap. It removed 0 rows.
6. **Session weights (A5).** Per training fold, from the pre-K2 within-group spread of the training persons' collapsed
   rows: σ = sqrt(Σ SS / Σ (n − 1)) per session, w = clip((σ_TT/σ_s)², 0.1, 1). On all persons this gives
   TT 1, Quali 0.27, Race 0.22 (audit: 1, 0.34, 0.30).
7. **Weights are applied** in:
   - critic-3 twin training (loss, inner validation, ridge init, head centring);
   - the Barcelona head;
   - critic 1 and critic 2 fine-tunes;
   - every closed-form nuisance refit;
   - the nuisance-only and exact-row comparators.

   They are not applied to the C2 bootstrap twins (not run in C4).
8. **Bootstrap twins.** C4 runs no C2 bootstrap twins (a C3-only comparison). It runs round E only.
9. **OLD reuses the C3 T0 and T2 runs** as they are. The weight hooks do not change the unweighted path, and the
   old-vs-new comparison was bit-identical.
10. **Pairs lost.** Exact telemetry rows not chosen as the K2 representative: 33 (logged, not reassigned).
    Barcelona-layout TT pairs: 0 in OLD and 0 after cleaning. All-session Barcelona pairs: 3 before, 3 in CLEAN_ALL.

11. **Primary A8 score.** The model's critic 3 setup part (what every build trains on its rows). Critic 1 at e = 0 is
    reported next to it, descriptive. The frozen rule says "pair accuracy" without naming the head; this choice was
    made after the rule was frozen and before any full-run result was seen.
12. **Adoption reading of A9 step 3.** A build is "worse" if the CI high of its contrast with OLD is < 0 for T0 or
    T2. CLEAN_TT vs CLEAN_ALL is decided only if both models exclude 0 in the same direction; otherwise the tie rule
    (CLEAN_TT).
13. **Big pairs (A9 step 6)** use σ_TT = 0.628 % (all-persons pre-K2 TT spread from the cleaning log).
14. **Code changed during the run.** The report, guard-off, TD3 and eval scripts, and a move of `fold_weights` into
    `c4_clean.py` (no logic change), were edited while training ran. Job hashes include a code digest, so a `--resume`
    of this run would redo jobs; it was not resumed.
15. **TD3 test on CLEAN_ALL** weights the critic fits per half; the referees stay unweighted (they judge laps, not
    train a ranking).

16. **TD3 test on CLEAN_ALL too.** Run as a within-build floor check (diagnostic, same command with
    `--session-weights`), not for selection (A10). The script caps workers at 4.
17. **A2 check coverage.** CLEAN_TT_BESTN predictions map to CLEAN_TT rows by parent row. Where best-of-n and the
    median pick different rows, there is no prediction, so the A2 contrast uses 380 of 435 pairs.
18. **Critic 1 at e = 0 equals critic 3** on the A8 test (identical numbers), as C3 found.
19. **Open point for Ibrahim.** The frozen A9 rule picks CLEAN_TT, but no model in it passes the TD3 floor (and both
    miss the placebo bar). The rule does not cover this; not settled by the coder.

## Timeline
- 08:30–08:46 cleaning code, the review's amendments, the builds.
- 08:46–08:51 sample weights, tests, driver, smoke.
- 08:52 training launched; 09:33 done.
- 09:34–09:37 guard-off, eval, report.
- 09:37–09:42 TD3 test CLEAN_TT (smoke, full); 09:43–09:52 TD3 test CLEAN_ALL (smoke, full); report with TD3.
