# A3 S4 pre-launch review (880 jobs, K* = 10k)

Inputs: spec docs/specs/A3_single_track_final.md v2 (§0, §0b), docs/handoff/A3_S3_S4_coder.md (52 choices),
docs/results/A3_S4a_replay.md, runs/a2_pilot/a3_s3_smoke.log, rlsetup/a3/{search,curves,rl,gp,ensemble}.py,
scripts/a3_search.py, runs/a2_pilot/a3_s1/analysis/s1_analysis.json, runs/a2_pilot/a3_s4_prep/prep.json.

## Verdict: GO. Nothing must change before launch.

None of the 52 choices biases the method comparison, breaks equal budget, or invalidates the curves or N_bar.
The rest are accepted without comment.

Checked in code (not just the coder doc):
- Equal budget and CRN. `check_budget` enforces j = 0..47 with seed 1000 + 100 r + j and the batch for every
  method. Unused batch-6 slots are logged and apply the same way to every method (items 6, 9, 11).
- No cross-method leakage. The RL critic's driven rows come only from the run's own `evals`
  (`RLAgent.training_rows`). The shared (setup, seed) cache is exact (bit-identical jobs), so cross-method hits
  return the same label the method would have measured (item 9).
- Hand-over and curves. `curves.handover_curve` uses `search.hand_over(evals, n)` on j < n only. n = 48 (QSS-CMA:
  16) is the final pick, as §5/§7 specify. The reach rule and N_bar ("reached and stays reached") match §7.4
  (items 2, 3, 28).
- RL loop. The ball rule compares the batch's best reliable label with the H(n) mean − σ_seed. The LCB score is
  y_mean + 1·std (ddof 0) in lap %, lower is better, and it matches the S4a replay definition. The actor ascends Q1
  (Q9). λ = α r / (7.5 G) puts the BC equilibrium at |δ| ≈ r. Z_RL moved 0.266 of 0.35, which agrees with that
  (items 33, 41, 46, 51).
- σ_seed = 0.177 s (D-3, 6/6 reliable, clean 0.91). The same number feeds TuRBO's GP noise and success rule and the
  RL ball.
- The manifest is frozen by `freeze_manifest(protocol.json)` before the first job is dispatched (item 50).

## PLACEHOLDERs: all accepted for launch
- Critic w_drv 1 / 4,000 steps. These are A2 CV-backed values (rounds 2 and 3 both chose w_drv 1; round 3 chose
  4,000 steps). S4a ran with exactly these settings and kept lcb_1, so the aggregator decision and S4 are
  consistent. They affect only RL's own efficiency, not fairness.
- Actor lr 0.025 / 250 steps. With a zero-init linear head and the λ calibration, the step size is set by the
  Q1/BC balance, not by lr. The dry check and Z_RL show the actor reaches about 0.75 r. This affects only RL.
- TuRBO GP bounds (length scale [0.01, 4], signal variance [0.05, 20] on standardised y, init 1.0). They are wide
  and are not tuned toward any method. Noise is fixed at σ_seed², so the noise bound plays no role. The values
  still need to be confirmed against the TuRBO reference code (spec §11.1, web research). This is not blocking.
  Log the share of fitted length scales that sit at a bound.

## A3 QSS batch: 681 points (spec "about 1,000"): acceptable
- The spec's own rule caps the batch at 540 sweeps + about 40 A1 + 200 box draws ≈ 780. "About 1,000" was an
  overestimate. The shortfall is the 99 sweep moves that leave the box or are infeasible. They cannot be labelled
  and should not be replaced by far-field points.
- What matters near the search, inside the ball, is the RL's own ±0.1 sweeps around its top-3 (up to 90 new per
  batch) and the QSS lap of every driven setup. Both are present.
- The batch is built without driven information (E13) and hashed (187dffbc…), so Z_RL and every repeat use the same
  set.
- Caveat to report: the S4a replay validated lcb_1 with the denser A2 QSS batches (941–1,059 rows), not with the
  A3 batch.

## Notes (not blocking)
1. Spec §2 says the manifest is "hashed and committed before launch". Commit runs/.../a3_s4/protocol.json as soon
   as the first `run` writes it (the hash already exists before any job runs).
2. RL has had no driven smoke; S3 smoke covered CMA-ES, local, TuRBO and QSS-CMA only. RL has a fake-label 6-batch
   test and a real-plumbing dry check. Optional: drive RL r0 batch 2 (8 jobs, about 5 min). The cache reuses it
   in S4, so it costs nothing extra. A crash in RL planning stalls the lockstep scheduler, which is resumable.
3. Run under `caffeinate`. Under item 7 a job that fails twice (for example the machine sleeping) becomes an
   unreliable label for whichever method owned it.

## Risks to watch during S4 (metric)
- Critic exploitation: claimed vs measured per RL batch; ensemble std at the picks; projection rate.
- RL ball collapse: r per batch. If r = 0.1 by batch 4 in most repeats, RL is reduced to local search.
- TuRBO GP degeneracy: length scales at bounds; L trajectory; share of failure batches.
- Unreliable-label rate per method (QSS-CMA smoke: 2/8, final pick 88.67 s vs native 87.04 s; expected for a
  driver-free optimum, reported only).
- Throughput: smoke b2 ran 32 jobs in 16.6 min (about 115 jobs/h) plus about 6 min planning between rounds. 880
  jobs at about 8 h of jobs + planning fits the 11 h estimate.

## Needs web-researcher (non-blocking)
- TuRBO-1 reference code (uber-research/TuRBO, turbo/gp.py and turbo_1.py): the exact lengthscale, outputscale and
  noise constraint intervals and the initial lengthscale, so that the gp.py PLACEHOLDERs can be cited.

## Questions for Ibrahim
None new. The bars (0.40 s, δ 0.15 s) are frozen at the first `run`. Change them before launch if wanted.
