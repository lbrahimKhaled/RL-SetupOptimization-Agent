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
| `ac_build_replica_v2.py` | Build `data/ac/replica_f1modell_v2.json` (Jad's AC SF70H replica with the R4 aero rule, the toe keys and the translator constants) from `data/F1MODELL`; needs `PYTHONPATH=<ocd_first_lap-f1>`; deterministic |
| `ac_damper_study.py` | The O2 damper study (superseded by O2 revised: dampers are fixed, knobs 13-14 are the heave springs): 16 setup.ini damper items at MIN / MAX, QSS and a driven flying lap with transient load / ride-height metrics; results in `docs/results/ac_dampers/` |
| `ac_heave_study.py` | The two heave-spring knobs (SPRING_RATE_HF / HR) at MIN / default / MAX: ground-contact gate, QSS lap, driven DemoPolicy flying lap with load / ride-height / pitch metrics; results in `docs/results/ac_heave/` |
| `bench_env.py` | D1 env throughput and demo-driver lap benchmark |
| `comparison/` | Data for the TUM vs OCD vs RL comparison: `export_tum_lap.py` (TUM's own lap, run in TUM's venv), `tum_pure_pursuit.py` (TUM's lap in OCD by pure pursuit), `export_rl_laps.py` (the RL driver's laps). Output and docs in [comparison/](../comparison/README.md) |
| `bench/` | Throwaway throughput measurements (vec env, SAC speed); not part of the pipeline. Windows driver: `platforms/windows/bench.ps1` |
