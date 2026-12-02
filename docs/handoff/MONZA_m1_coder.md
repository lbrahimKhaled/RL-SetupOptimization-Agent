# M1 Monza driver (`monza_f1_m1`), coder report, 27 Nov 2026

Spec: `docs/specs/MONZA_driver_m1.md` incl. Ibrahim's decisions. ocd_first_lap untouched (run with
`PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1`). Nothing committed, full run not launched.
R6b folder `runs/mac/D2/bcn_f1_r6b` opened read-only: sha256 of all 303 files identical before and after the smoke.

## 1. What was built (spec §6)

- **Cross-track warm start** `warm.transfer` (`train._transfer_init`, `agent.warm_start`, `agent.transfer_env_diffs`):
  - loads actor, both critics + targets, log alpha and the three Adam states from R6b `best_aided.zip`; step counter 0;
  - asserts `warm.init_sha256` (a57d0136…; a wrong sha gives `init_mismatch`, checked end to end);
  - env may differ from R6b's `config.json` only in `track, reference, reward.split_units, reward.split_at_m,
    retry.start_step, eval_laps` (full env compared, reward and training aids included; anything else = `init_mismatch`);
  - no init buffer; demos on the Monza env (`ensure_demos` + `prefill_replay_buffer`, no BC, no `bc/` folder);
  - `lifetime_steps_offset` is not set in status.json: the source lifetime (7M + 1M = 8M) is only in provenance.json.
- **Second eval set** `TrainConfig.second_eval` (`train.second_eval_set`, `callbacks.TrackEvalCallback`): Barcelona with
  R6b's env verbatim except `eval_laps` 6 (asserted against R6b's config.json at launch), every 250k + step 0 + end,
  records in `evals_bcn.jsonl`, never saves last.zip or the buffer; its wall time is booked as eval time.
- **Best rule** `TrainConfig.best` (`callbacks.m1_eligible`, `m1_better`, `BestTracker`): step > 0, ≥ 2 det flying laps,
  ≥ 7/10 clean stochastic; score = fastest det flying lap; within 0.05 s more sto_clean wins, then lower sto_fastest_s.
  Writes `best_monza.zip` / `best_bcn.zip` atomically, step + score to status.json `best_monza` / `best_bcn`, det trace
  copied to `laps/<track>_best_det.npz`. best.zip / best_aided.zip are never written. Rebuilt from the evals on resume.
- **Per-eval fields** (`evaluate.transfer_fields`, both tracks): `det_flying_s`, `det_fastest_s`, `det_n_flying`,
  `sto_clean`, `sto_fastest_s`, `sto_mean_clean_s`, `fail_sites` (det + sto counts per unit), `gap` (÷ QSS on the line:
  Monza 86.542 s, Barcelona 80.10 s), `critic_loss`, `lr_scale`; alpha, entropy, Q vs MC as before.
- **Files**: `checkpoint_interval=None` disables step_*.zip (also 0); `replay_buffer_save_every=100k` = buffer + last.zip
  at every Monza eval (and at the 20k critic-check eval and the end). Det traces only `laps/{monza,bcn}_{last,best}_det.npz`.
- **lr / alpha / warm-up**: scale 1.0 to 3.0M, linear to 0.01 at 6.0M, total 6.5M; alpha learned from 0.0607;
  20k frozen actor + alpha, 0 offline steps; retries and crash emphasis ×3 from step 0.
- **Stop rules** `TrainConfig.escalate` (`callbacks.EscalateStop`): E1 at 750k, E2 at 2.0M; graceful stop (final eval,
  last.zip + buffer), `stop_reason escalate_E1|E2`. A resume after that is refused unless it passes any `escalate.*`
  override (the keeper's plain resumes are refused, so it gives up after 5 tries).
- **Start checks** (`callbacks.StartChecks`): at every learn() start, lr_scale / retries / crash factor are recorded in
  status.json `start_checks` and the run stops if they differ from the schedule.
- **TB**: SB3 logger gets `eval/*` and `eval_bcn/*` (fastest lap, flying count, sto clean, gap, critic loss, lr scale);
  `scripts/evals_to_tb.py` (keeper) now also writes `m1/*` tags and mirrors `evals_bcn.jsonl` to `tb_evals_bcn/`.
- Presets `monza_f1_m1`, `monza_f1_m1_smoke` (150k; Monza every 25k with 3 sto laps, Barcelona at 0 and 150k, clean bar
  2/3 for the smoke only).
- `docs/results/monza_line/line_iqp_w3.csv` = probe CSV, byte-identical (sha256 a75ae77e…).

## 2. Files changed

- `rlsetup/driving/{train_config,train,callbacks,agent,evaluate}.py`
- `scripts/evals_to_tb.py`; `scripts/track_transfer_probe.py` (`failure_site` moved to `evaluate.py`, re-imported, unchanged)
- `tests/test_m1.py` (new, 18 tests); preset allow-lists extended in `tests/test_{corner_line,lr_decay,r2,r4,r6,retry}.py`
- new, untracked: `docs/results/monza_line/line_iqp_w3.csv`, `data/qss_profile_Monza_bcn_f1_best_sf70h_f1_brake15000.npz`,
  `data/corner_table_87d32085d61a.json` (standard keyed caches, written by the smoke), `data/demos/demos_{2003feacc9e3,aba3ff891bce}.*`
  (gitignored, 130 MB each; both are needed so the launch reuses them)

## 3. Tests (actual output)

- `tests/test_m1.py tests/test_track_transfer_probe.py`: `28 passed in 1.91s`.
- Full fast suite `pytest -q -m "not slow"`: `4 failed, 883 passed, 8 skipped, 6 deselected in 87.47s`. The 4 are the
  known pre-existing ones (same before my changes: `4 failed, 865 passed`):
  `test_qss_profile::test_cached_file_matches_fresh_computation`, 3 × `test_r4_scratch` (preset list lacks
  `bcn_f1_r6_scratch`). Slow suite not run.

## 4. Smoke (scratch run dir, deleted afterwards)

`monza_f1_m1_smoke` with `total_timesteps 60000, eval.interval 10000, second_eval.interval 20000,
replay_buffer_save_every 10000, escalate.e1_step 30000`, then resumed to 45k.

- Warm start: sha OK, env diffs exactly the 6 allowed fields, alpha 0.0607, source lifetime 8M (provenance only).
- **Demo gate on Monza failed at steering noise 0.05** (clean 0.25, 263 episodes) and **passed with the built-in
  fallback 0.025** (clean 0.86, 143 episodes, 200,262 transitions; ~2 min total). See §6.1.
- **Prefill 192,792 transitions** (48,198 rows × 4; 7,470 dropped by the usual trim to equal columns). See §6.2.
- start_checks at step 0: lr_scale 1.0, actor lr 1e-4, critic 3e-4, retries on in 4/4 envs, crash factor 3 (horizon 50).
- Step 0 Barcelona: det laps 85.17257951913174 / **84.5078785667945** / 84.52116 / 84.62505 s, off at U8 (3,967 m) in
  lap 5 = R6b / the probe bit for bit; sto 2/3 (seeds 0-2). Step 0 Monza: off U1 at 933.6 m, sto 0/3 at U1 (= probe).
- Frozen phase: Monza and Barcelona evals at 0, 10k, 20k bit-identical (frozen actor). Unfreeze at 20k; critic check
  0.385 > 0.08 (event `critic_not_converged` only, per spec). Critic loss 40.2 (10k) → 15.4 (20k) → 10.9 (30k); alpha
  0.061 → 0.115 at 30k.
- `best_bcn.zip` written at 20k (eligible under the smoke bar); no Monza eval eligible (no lap), so no best_monza.zip.
- E1 at 30k fired → final evals → `done: escalate_E1`, last.zip + buffer saved (step 30000, paired).
- Resume without an escalate override: refused (`resume_refused` event, exit 0). Resume with
  `--set total_timesteps=45000 --set escalate.e1_step=None`: buffer 222,788 transitions loaded (prefill + 30k), no lag
  warning, start_checks OK at 30k, evals at 40k and 45k, `completed`.
- Files in the run dir: `checkpoints/{last,best_bcn}.zip`, `replay_buffer.pkl` (1.30 GB), `laps/{monza_last,bcn_last,
  bcn_best}_det.npz`, logs (evals.jsonl, evals_bcn.jsonl, status/config/provenance/demos/probe_starts.json, probes.jsonl,
  train_stats.jsonl, bonus_state.json, stdout.log, sb3/, sb3/resume1/; tb_evals*/ after the mirror). **No step_*.zip,
  no best.zip / best_aided.zip, no bc/, no second buffer.**
- Throughput: 255-258 env steps/s frozen, 217-233 unfrozen (includes guard probes and the 1.3 GB buffer writes).
- Measured forgetting already: Barcelona det went off at U1 (742 m) at 30k, 10k steps after the unfreeze.

## 5. Launch / resume

Commit first (strict_provenance refuses a dirty rlsetup tree). `train.overrides` sets forkserver, so spawn is passed
explicitly (forkserver failed under the sandbox for R6b).

```sh
cd /Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent
export PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1 OMP_NUM_THREADS=1
caffeinate -i nohup platforms/mac/train.sh --preset monza_f1_m1 --seed 0 --run-name monza_f1_m1 \
  --set vec_start_method=spawn >> runs/mac/monza_f1_m1_stdout.log 2>&1 &
# after ~3 min, the keeper (resume on crash + TB mirror every 3 min):
nohup runs/mac/keeper_f1_nostop.sh monza_f1_m1 >> runs/mac/keeper_monza_f1_m1.log 2>&1 &
# manual resume (after E1/E2 add e.g. --set escalate.e1_step=None):
caffeinate -i nohup platforms/mac/train.sh --resume --preset monza_f1_m1 --seed 0 --run-name monza_f1_m1 \
  >> runs/mac/monza_f1_m1_stdout.log 2>&1 &
.venv/bin/tensorboard --port 6013 --host 127.0.0.1 --logdir_spec \
  m1:runs/mac/D2/monza_f1_m1/seed0/tb_evals,m1_bcn:runs/mac/D2/monza_f1_m1/seed0/tb_evals_bcn,m1_sb3:runs/mac/D2/monza_f1_m1/seed0/sb3
```

## 6. Things to check (not decided by me)

1. **Demo steering noise on Monza.** R6b's demo config (0.05) fails the 0.8 gate on Monza (0.25 clean). The existing
   fallback (DECISIONS #14, 0.025, PLACEHOLDER) passed at 0.86, so the run uses 0.025-noise demos (recorded in
   demos.json `noise_std` and `fallback_from`). The spec assumed the Barcelona recipe passes as is; architect to confirm.
2. **Prefill count** is 192,792 transitions, not 200k (the existing column trim). Spec §7 says "prefill count is 200k".
3. **E2 reading**: "best det_fastest_s" = fastest det flying lap of any Monza eval so far, eligible or not; no flying
   lap at all counts as > 94 s (fires). E1 counts every eval incl. step 0 and the 20k critic-check eval.
4. **Small extra logs** beyond spec §4: `evals_bcn.jsonl`, `tb_evals_bcn/`, `bonus_state.json` (R6b corner schedule,
   184 B), `probes.jsonl`, `train_stats.jsonl`, `demos.json`, `probe_starts.json`.
5. The Barcelona `data/` QSS cache key does not match (as in the probe), so it is recomputed in memory at every start and
   resume (~40 s); numbers unchanged (bit-identical laps above).
6. Commit with the code: the CSV and, recommended, the two new `data/` cache files (Monza QSS, corner table).
7. Determinism: as before (torch 1 thread, CPU, seeded); resume is not bit-identical to an uninterrupted run (env
   episodes restart); subprocess envs, no known nondeterminism on CPU.
