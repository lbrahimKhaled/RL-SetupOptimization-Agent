# scripts

Command-line tools. Run from the repo root.

| Script | Use |
|---|---|
| `build_qss_profile.py` | Rebuild the cached p0 QSS speed profile in `data/` |
| `collect_demos.py` | Collect or reuse the demonstration dataset for a preset (with the clean-fraction gate) |
| `run_d2_full.sh` | Unattended D2 run: demos once, seeds 0 to 2 in sequence, then the report. Launch it through `platforms/mac/run_d2_full.sh` (Windows port: `platforms/windows/run_d2_full.ps1`) |
| `check_line_starts.py` | Settle check every 100 m along a preset's xi_ref (drive line) and, with `--demos`, its demo dataset clean rate (fills the demo cache the run reuses) |
| `seed_summary.py` | Per-seed progress table of a run (read-only); produces `SEEDS.md` |
| `d2_report.py` | D2 done-criterion report (DECISIONS #12) |
| `evals_to_tb.py` | Mirror `evals.jsonl` into TensorBoard (`tb_evals/`; warm-started runs also `tb_evals_lifetime/` on the lifetime step axis, chained over warm starts) |
| `r4_dry_check.py` | R4 dry check: builds `--preset f1_r4` (lifetime offset) and relabels the f1_best_w35 buffer in memory (chain / anchor / F_v / entry-exit stats; the file is not written) |
| `keeper_check.py` | Keeper stop / no-resume checks (reportable clean lap 2 <= the run's `trigger_lap2_s`, 95 s; any evaluation for a never-fade run (R3); R2 run ended itself) and the `pgrep -f` pattern of a run (`pattern RUN`, no prefix matches) |
| `fetch_track_geometry.py` | C2a: bacinger/f1-circuits centre lines (pinned commit, MIT) -> TUM-format files in `data/tracks_extra/` (+ JSON provenance), direction and start from the R2 gate, PLACEHOLDER width; prints the gate table. Stops when a raw file's sha256 differs from its sidecar unless `--update`; `--offline` re-converts from disk. Raw downloads in `data/tracks_extra/raw/` (gitignored) |
| `critic_c2_data.py` | C2a data build: setups -> rows A / S, laps -> style numbers, R2 gate table (closure gap, per-game |corr|, sign), track z (+ report-only z of the failing candidates), fast tail of `gap`, style summary, counts vs the C2 review; writes `runs/critic_c2_data/<UTC>/`; style cache in `runs/style_cache/<env>/` (`--no-cache`: neither read nor written) |
| `critic_c2*.py`, `critic_c3*.py`, `critic_c4*.py`, `fetch_track_geometry_c3.py` | Setup critics C2-C4 (data builds, training, sweeps, evaluation, TD3 checks, bundles); specs `docs/specs/C2_style_critic.md`, `C3_critic_trials.md`, `C4_clean_data.md`, results `docs/results/critic_c*.md` |
| `actor_a1.py`, `actor_a1_deliver.py` | A1 setup actor (offline selection, 5-seed delivery); spec `docs/specs/A1_setup_actor.md`, results `docs/results/actor_a1.md` |
| `a2_pilot.py`, `a2_round2.py`, `a2_analyse.py`, `a2_local_actor.py` | A2 OCD pilot: job lists, the job scheduler (`a2_pilot.py run`), round-2 loop, analysis, local actor; specs `docs/specs/A2_*.md` |
| `a3_s1.py` | A3 S1 R6b measurement protocol: diagnostics D-1 / D-2 / D-3 (frozen hashed manifests, run through `a2_pilot.py run`) and the K* rule (`analyse`); spec `docs/specs/A3_single_track_final.md` §3 |
| `a3_s2.py` | A3 S2 sanity check: bound table, applied OCD diff, QSS attribution by knob group, the 9-job pert4 ablation at K* = 10k (+ 1 K*-length check job); spec §4; results `docs/results/A3_S2_sanity.md` |
| `a3_search.py` | A3 S3/S4 search runner: shared batch 1, RL agent / CMA-ES / TuRBO-1 / local random search / QSS-CMA batch by batch on one A2 scheduler (resumable per batch), `prepare` (A3 QSS batch, Z_RL, Z_QSS), S5-curve re-test list; spec §5–§7. A3-fix methods `rlfix`, `rlfix_noactor`, options `--clone-from ROOT`, `--smoke-batches N` (spec "A3-fix"); `--confirm` = A3-confirm (rlfix / rlfix_noactor / turbo, repeats 5-9, root `a3_confirm`, protocol checked against a3_fix / a3_s4b, seed check on disk; spec "A3-confirm") |
| `a3_s5.py`, `a3_s5_compare.py`, `a3_confirm_compare.py` | A3 S5 final evaluation (`plan` / `run` / `status` / `analyse`; `--fix` = the 10 A3-fix picks on 900-909, `--confirm` = the 15 A3-confirm picks + lookup02 + native on the fresh seeds 920-929), the a3_s5 vs a3_s5fix table, and the pre-registered A3-confirm comparison (primary pace gain and rule, fastest laps, pooled repeats 0-9); spec §7, "A3-fix", "A3-confirm" |
| `a3_s4a.py` | A3 S4a offline replay test of the selection aggregator (R5 forward folds, R6b leave-one-setup-out); spec §6; results `docs/results/A3_S4a_replay.md` |
| `ac_build_replica_v2.py` | Build `data/ac/replica_f1modell_v2.json` (Jad's AC SF70H replica with the R4 aero rule, the toe keys and the translator constants) from `data/F1MODELL`; needs `PYTHONPATH=<ocd_first_lap-f1>`; deterministic |
| `ac_damper_study.py` | The O2 damper study (superseded by O2 revised: dampers are fixed, knobs 13-14 are the heave springs): 16 setup.ini damper items at MIN / MAX, QSS and a driven flying lap with transient load / ride-height metrics; results in `docs/results/ac_dampers/` |
| `ac_heave_study.py` | The two heave-spring knobs (SPRING_RATE_HF / HR) at MIN / default / MAX: ground-contact gate, QSS lap, driven DemoPolicy flying lap with load / ride-height / pitch metrics; results in `docs/results/ac_heave/` |
| `bench_env.py` | D1 env throughput and demo-driver lap benchmark |
| `comparison/` | Data for the TUM vs OCD vs RL comparison: `export_tum_lap.py` (TUM's own lap, run in TUM's venv), `tum_pure_pursuit.py` (TUM's lap in OCD by pure pursuit), `export_rl_laps.py` (the RL driver's laps). Output and docs in [comparison/](../comparison/README.md) |
| `bench/` | Throwaway throughput measurements (vec env, SAC speed); not part of the pipeline. Windows driver: `platforms/windows/bench.ps1` |
