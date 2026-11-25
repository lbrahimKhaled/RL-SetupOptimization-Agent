# A1 coder report: TD3 setup actor

Spec: `docs/specs/A1_setup_actor.md` (incl. lead amendment L1) with the binding review `docs/specs/A1_review.md`
(A1–A12). Worktree branch `actor-a1`. Nothing committed by the coder.

Status (23 Nov, 12:20 UTC): after C4 the game critic stays the C3 one (T0|E on the OLD build). The full offline test
(10k steps), the report, the 5-seed delivery and `docs/results/actor_a1.md` are done. Winner: top_a1_q1.

## Code
- `rlsetup/actor/config.py`: arms (23), α grid, ActorConfig, the pre-registered selection text.
- `rlsetup/actor/model.py`:
  - actor (2 × 256 ReLU, tanh into the support box);
  - differentiable K_b and lift penalties;
  - `feasible` (K_b ≥ 0 and no `lift_warnings`);
  - `to_setup`.
- `rlsetup/actor/score.py`: the one scoring path (`TwinScore`). It applies the Barcelona head per row and keeps the
  critic frozen.
- `rlsetup/actor/anchors.py`: pools from the training half, top sets (A3), BC min over the set, D8 projection.
- `rlsetup/actor/train.py`: one training job (λ of A1, K_ref of A7a, 50 % uniform-ĝ copies).
- `rlsetup/actor/bundle.py`: actor bundle save/load, critic sha256 check, `propose`.
- `scripts/actor_a1.py`:
  - offline test jobs;
  - report with the selection rule (SEL/REP, gates (i)–(v), ties, fallback, REP confirmation, C3 controls);
  - driver with resume by job hash.
- `scripts/actor_a1_deliver.py`:
  - 5-seed delivery on all rows against a given critic-1 bundle, with G, D*_ref and K_ref recomputed;
  - Barcelona proposals at uniform ĝ (median style and each Barcelona person with a style, up to 8) in normalised
    and OCD units, before and after projection;
  - each proposal reports q1/q2, K_b, the lift warnings, the nearest real setup, distance / D*, the coast-lock value
    with its note, the hard rule at the outputs, and the between-seed spread.
- Tests:
  - `tests/test_actor_units.py` (synthetic);
  - `tests/test_actor_report.py` (selection on synthetic outputs);
  - `tests/test_actor_data.py` (delivered critic bundle and data read in place; skips when they are absent).

## How to run (critic paths are arguments; no default critic)
```
CRIT="--c3-run runs/critic_c3/<td3 run dir> --fit <fit stem, e.g. T0_E> --placebo <placebo stem, e.g. placebo_E>"
.venv/bin/python scripts/actor_a1.py $CRIT --smoke --workers 2          # 2 jobs, run 0, 2k steps
.venv/bin/python scripts/actor_a1.py $CRIT --workers 4 [--steps 10000] [--resume DIR]
.venv/bin/python scripts/actor_a1.py --report --resume DIR              # paths read from DIR/config.json
.venv/bin/python scripts/actor_a1.py --deliver --resume DIR --critic-bundle <critic-1 bundle .pt> [--arm NAME] [--workers 4]
```
- The C3 TD3-test run dir must contain:
  - `fits/<fit>_run{r}.pt` (a dict with 'c1' and 'c3' twins);
  - `fits/<placebo>_run{r}.pt` ('c3');
  - `referees/referees_run{r}.pkl/.json`;
  - `config.json` (data build name and hashes; checked against the loaded build).
- `ascent/<fit>_run{r}.npz` is optional; the C3 control rows are reported only when it is present.
- Data build: by default the one named in the run's config; `--data-dir` overrides it. Delivery takes the data build
  named in the bundle's provenance and checks its build hash.
- In zsh, expand `$CRIT` with `${=CRIT}` or write the arguments out.

## Tests
`.venv/bin/python -m pytest -q tests/test_actor_units.py tests/test_actor_data.py tests/test_actor_report.py tests/test_c3_*.py`
→ 76 passed in 7.54 s (23 Nov, 04:14 UTC).

## Launch log (UTC, 23 Nov 2026)
| Time | Event |
|---|---|
| 04:08 | Work resumed after the usage-limit pause. |
| 04:09 | Actor + C3 tests green. |
| 04:10:15 | Smoke (A10): run 0, arm top_a1_q1, critic 1 and placebo, 2k steps. Each job took 4.0 s (train 2.9 s). This smoke dir was removed (code before the path change). |
| 04:10:27 | The full offline test was launched (690 jobs, 20k steps, 8 workers). |
| 04:12:22 | The full test was stopped on the lead's change of plan; 16 jobs had finished. The partial outputs are kept in `runs/actor_a1/offline_20261123_041027Z_stopped`. They are against the old critic and are not used. |
| 04:13 | Code check with the path arguments: runs 1–2, 2 arms × 3 critics, 300 steps, report, and delivery (50 steps, 2 seeds), all in a temporary dir. Report and delivery ran end to end; the delivery's state convention matched `C3Bundle.state` on the spot-checked rows. |
| 04:14:39 | Final smoke with the final code: `runs/actor_a1/offline_smoke_20261123_041439Z`. Each job took 3.4 s (train 2.5 s). |
| 10:19:12 | Lead (after C4): the game critic stays the C3 one (T0\|E, OLD build). Actor tests green (20 passed). Smoke against `runs/critic_c3/td3_20261122_175040Z` (`--fit T0_E --placebo placebo_E`): 2 jobs, 3.3 s each. |
| 10:19:28 | Full offline test launched: 690 jobs, 20k steps, 4 workers, `runs/actor_a1/offline_20261123_101928Z`. |
| 10:33:30 | 20k timing with a measurement job on the other cores: run 0 (69 jobs) took 830 s, so 10 runs ≈ 2.3 h, over the lead's ~2 h budget. Stopped (71 jobs done, kept in `runs/actor_a1/offline_20261123_101928Z_stopped_20k`, not used); the 4 orphaned workers killed by PID (cwd checked). |
| 10:34:02 | **Relaunched at 10k steps** (lead's rule: 10k if 20k does not fit ~2 h): 690 jobs, 4 workers, `runs/actor_a1/offline_20261123_103402Z`. Run 0 took 382 s, so ETA ≈ 11:38 UTC. |
| 12:05:18 | Offline test done: 690/690 jobs, 5,474 s wall, no errors. Report: winner top_a1_q1 (eligible: top_a1_q1, top_a1_qmin; tie -> Q1), confirmed on REP. |
| 12:08:56 | Delivery: 5 seeds, 10k steps, against `runs/critic_c3/bundles_20261122_final/T0_E_critic1.pt`, `runs/actor_a1/deliver_20261123_120856Z` (110 s). 40 Barcelona proposals, all feasible before projection. |
| 12:20 | `docs/results/actor_a1.md` written. Sim round trip of the proposals: for the sim-runner. |

## Timing (for planning the full run)
- At 8 workers, 20k steps (from the stopped run): Q1 arms take 36 s per job and q_min arms 46–48 s. No job is above
  120 s, so A10 keeps 20k steps.
- Full grid: 690 jobs (23 arms × 3 critics × 10 runs).
  - At 4 workers and 20k steps: about 690 × 40 s / 4 ≈ 1.9 h (an estimate; per-job time should drop with less
    contention).
  - At 10k steps: about 1 h.
- If the 2 h limit binds: cut to 10k steps first, then drop the α = 0.25 column (lead's order).

## Deviations and choices the spec leaves open
1. **Actor input s̃.** For the critic-3 and placebo arms, s̃ comes from the run's critic-1 style transform, so every
   actor sees the same state. Critic 3 and the placebo ignore s̃ (they have no style input).
2. **Anchor-free arms** (BC weight 0) use λ at α = 1. Only the ratio of λ to the penalties matters there.
3. **Which arm the gates use.**
   - Gates (ii)–(v) and the primary are taken on the critic-1 arm (the delivered candidate).
   - Gate (i) compares the same arm trained on the real critic 3 against the placebo critic 3 (L1).
   - The critic-1 arm against the placebo is reported, not gated.
4. **Straight random control.**
   - One direction is drawn per (run, context) and shared by all arms.
   - Its length is the arm's own ‖π − p0‖ after projection.
   - It uses the same box clip and projection as the arm.
5. **Top sets for B contexts.** Projection anchors and top sets are A setups ranked by the arm's critic at the B row's
   state (A2). A layout absent from half A falls back to the game's pool; this is counted in the job json.
6. **Lift penalty.** It uses the 2 cm margin of `lift_warnings`. All constants are imported from `ocd_lap.aero_map`.
7. **Unique setup** means p rounded to 1e-8 (as in C3's `budget`).
8. **D*_ref (A1)** is the median over the training half's (game, layout) cells of C3's `budget()` D*, computed on the
   training half itself.
9. **Runs without a qualifying referee.** Each run's referee qualification comes from C3. Runs whose GBT and kNN both
   fail are left out of the primary, as in C3 (runs 0, 5 and 9 for the current critic).
10. **Smoke run.** The smoke runs on run 0, as A10 says. Run 0 has no qualifying referee, so the smoke checks timing
    and outputs only.
11. **Barcelona styles.** The data has 7 Barcelona persons with a style, so all 7 are used (no spanning selection
    needed). Each person's style is their first Barcelona style row. Docs label them person 1–7.
12. **Barcelona projection at delivery** uses the Barcelona layout across games (all rows), ranked at the uniform-ĝ
    state. Distance to support is the nearest unique Barcelona setup of any game, in units of the median Barcelona
    cell D* on all rows.
13. **Delivery checks** that the bundle's car equals the default car config used by the penalties.
14. **Worker cap.** The code refuses more than 8 workers. The lead's current cap is 4 workers.

15. **Steps.** 10k instead of the spec's 20k (lead's 2 h budget; 20k projected 2.3 h with a measurement job on
    the other cores). Delivery uses the same 10k.

## Not done
- The sim round trip of the Barcelona proposals (sim-runner's step after delivery).
