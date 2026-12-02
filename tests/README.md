# tests

```bash
python -m pytest -q -m "not slow"    # fast suite
python -m pytest -q                  # everything (long runs, 200-reset statistics)
```

| Area | Files |
|---|---|
| Env and reference | `test_env.py`, `test_env_slow.py`, `test_reference.py`, `test_line_reference.py`, `test_qss_profile.py` |
| Demos, BC, agent | `test_demo_driver.py`, `test_demos_bc.py`, `test_agent.py`, `test_callbacks.py` |
| D2 pipeline | `test_d2_slow.py`, `test_report.py`, `test_run_d2_full.py` (bash, skipped on Windows), `test_run_d2_full_ps1.py` (Windows only), `test_provenance.py` |
| R1 reward | `test_r1.py`, `test_r1_slow.py`, `test_relabel.py` |
| R2 training aids (corner bonus, focus, low noise) | `test_r2.py`, `test_r2_slow.py` (sf70h_f1 + f1_best_w35 run folder) |
| R3 bigger bonus (relabel, never-fade schedule, keeper, offset chaining, focus init state) | `test_r3.py` (a few tests need the f1_r2 run folder) |
| R4 speed profile (g, Φ_v telescoping / bit identity, entry / exit tracker and take-back, relabel vs env ground truth, preset f1_r4, fallback pieces, logging) | `test_r4.py` (a few tests need sf70h_f1 / the f1_best_w35 run folder) |
| R4 from scratch (preset f1_r4_scratch vs its control, demo rewards, corner terms in the demo dataset and buffer, n-step targets, w(0) offline) | `test_r4_scratch.py` (one test needs the f1_best_w35 run folder) |
| C2a setup-critic data (loader + dedup, per-game gap, knob map, lap -> style input, R2 gate, placeholder line, style port vs pinned style-rl (needs pandas + the style-rl repo, else skipped), R4 transform, cache env + prune, gate sign / lap index, later-export fill, distance ties, per-game stop rule, ranking within session, adapter contract, track scaler, determinism, no usernames in outputs or cache) | `test_c2_data.py`, `test_c2_knobs.py`, `test_c2_style_input.py`, `test_c2_geometry.py`, `test_c2_style.py`; synthetic export `c2_fixture.py` |
| C2b-C4 critics, A1 actor | `test_c2_ensemble.py`, `test_c2b_*.py`, `test_c3_*.py`, `test_c4_*.py`, `test_actor_*.py`; fixtures `c2b_fixture.py`, `c2b_dummy_adapter.py` |
| A2 pilot, A3 S1 protocol (need sf70h_f1: `PYTHONPATH=<ocd_first_lap-f1>:.`) | `test_a2_pilot.py`, `test_a2_round2.py`, `test_a2_local_actor.py`, `test_a3_s1.py` |
| A3 search runner, RL agent, S5, A3-fix variants (`rlfix`, `rlfix_noactor`: radius reference and floor, minimum distance, incumbent re-drive, scaled ball, diverse slots, runner options; synthetic labels; need sf70h_f1) | `test_a3_search.py`, `test_a3_rl.py`, `test_a3_s5.py`, `test_a3_fix.py` |
| AC SF70H knobs (`rlsetup/ac`, spec `docs/specs/AC_CAR_knobs.md`): knob space and grid (T6, T11), translator on the real OCD path (T1-T5, gate), non-AC path untouched (T7), spawn / forkserver (T8), env integration, aero validity and QSS effect table (T9, T10, slow) | `test_acknob_space.py`, `test_acknob_translate.py`, `test_acknob_nonac.py`, `test_acknob_processes.py`, `test_acknob_env.py`, `test_acknob_sim.py`; helpers `ac_helpers.py`. Need `PYTHONPATH=<ocd_first_lap-f1>` (the venv's default ocd_lap lacks the AC CarSpec fields: they skip there) |
| Helpers and golden data | `conftest.py`, `sb3_helpers.py`, `r1_golden.py`, `relabel_truth.py`, `speed_truth.py` |
