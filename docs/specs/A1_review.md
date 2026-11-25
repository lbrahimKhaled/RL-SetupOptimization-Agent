# A1 review: TD3 setup actor (offline, frozen C3 critic)

Reviewed: `docs/specs/A1_setup_actor.md` (draft of 22 Nov), against `docs/research/td3_setup_actor.md`,
`docs/research/critic_for_td3_actor.md` §3.2, `scripts/critic_c3_td3.py`, `rlsetup/critic/c3_bundle.py`,
`rlsetup/critic/knobs.py`, the C3 TD3-test artefacts in `runs/critic_c3/td3_20261122_175040Z`, the C3 QA review (B1)
and the C3 sim-compliance note. Not reopened: the 15-knob hard rule, uniform query game, ReLU tie, the C3 selection.

Labels: [F] formulation / Ibrahim's decisions, [C] code or a measurement I ran (read-only, scratch scripts, nothing
written to the repo except this file), [P] paper, [J] my judgement.

## 0. Measurements behind the rulings [C]
Split run 0 (half A), `T0_E_run0.pt` critic 1, unless stated.
- A rows 10,844, of which exact + style 536. The 500 B contexts per run are the exact + style rows of B.
- q1(s, p_data) over the 536 style rows: std 0.173, mean|q| 0.37. Within-cell setup swap q1(s, p') − q1(s, p_data):
  std 0.26. So context variance does **not** dominate the batch std here; the problem with D4 is a different one (below).
- |∇p q1| at data rows: median 0.94 (p10 0.78, p90 1.10); runs 1 and 2: 0.80 and 0.90. Very stable within a run.
- Placebo critic (`placebo_E`, critic 3 on permuted p): |∇p q1| at data rows 0.96 (run 0), **0.024** (run 1), 0.87
  (run 2); p10–p90 band very narrow (guard-shaped). The real critic's gradient norm is the same size as a
  setup-blind guard's gradient: QA B1 seen from the gradient side.
- D* (C3 budget, B, run 0): median 0.60 (p10 0.54, p90 1.23) in normalised units.
- Unique A setups per (game, layout) cell: median 13, p10 3, min 1 (112 cells).
- Probe (own-row BC, 4k steps, batch 256, actor 2×256, tanh into A's support box, 536 style rows):

  | λ | median ‖π − p_data‖ | claimed Δq | share of knobs within 2 % of a box edge |
  |---|---|---|---|
  | spec D4, α = 0.5 / 2.5 / 10 (λ = α / 0.173) | 2.46 / 2.66 / 2.72 | 1.13 / 1.14 / 1.14 | 0.83 / 0.87 / 0.88 |
  | amended D4, α = 0.5 / 1 / 2 (in D* units) | 0.27 / 0.48 / 0.76 | 0.23 / 0.39 / 0.59 | 0.18 / 0.25 / 0.32 |

  Under the spec's λ every α gives the same actor: the anchor is inactive, outputs sit on the box edges at ~4.5 D*.
  The 20 anchored arms would all collapse onto the anchor-free arm.
- Cost: actor + critic step, batch 256, 1 thread: 0.62 ms (Q1), 0.78 ms (q_min). Machine: 4 performance + 6
  efficiency cores, 16 GB; no other heavy job running at review time.
- Artefacts: for all 10 runs `fits/T0_E_run*.pt` (dict with 'c1' and 'c3' twins, loadable with
  `torch.load(weights_only=False)`), `fits/placebo_E_run*.pt` ('c3' only), `referees/referees_run*.pkl` (2.2 MB,
  needs sklearn from `runs/critic_c3/_pylib`), `ascent/T0_E_run*.npz` and `ascent/placebo_E_run*.npz` (per-context
  `ctx`, `person`, `budget` = D*, Q1/q_min/random/lookup gains). The B-setup sets U behind D*, the lookup setups and
  the ascent freeze points are **not** stored; U and the contexts are deterministic and recomputable with
  `contexts()` / `budget()`. Reuse as planned is possible. Note `runs/critic_c3` in this worktree is a symlink into
  the main checkout: open read-only, write nothing under it.
- `lift_warnings` [C]: defined in `ocd_lap/aero_map.py`, re-exported by `ocd_lap/translator.py`; pure arithmetic on
  `aero_level`, `aero_front_share`, `ride_height_front_m`, `rake_m` of a `Setup`; no simulator, no side effects. Cheap.
  It returns strings and is not vectorised; `aero_coefficients` and the constants (`H_REF_FRONT_M`, `H_REF_REAR_M`,
  `SENSITIVITY_PER_M`, `CL_MAX`) are public module names.

## 1. Verdicts per layer

| Layer | Verdict |
|---|---|
| D1 objective (γ = 0 DPG on frozen critic + BC, no target nets / smoothing / noise) | APPROVE |
| D2 critic (T0|E critic 1; placebo-actor control) | APPROVE-WITH-AMENDMENTS (A6) |
| D3 anchors (own-row, top-set nearest, λ = 0 and anchor-free references) | APPROVE-WITH-AMENDMENTS (A2, A3) |
| D4 λ normalisation | **CHANGES-REQUIRED** (A1) |
| D5 Q1 primary, q_min arm | APPROVE |
| D6 architecture / inputs / optimiser | APPROVE-WITH-AMENDMENTS (A4) |
| D7 uniform-ĝ copies | APPROVE-WITH-AMENDMENTS (A5, A8 gate v) |
| D8 feasibility | APPROVE-WITH-AMENDMENTS (A7) |
| D9 seeds | APPROVE |
| §3 offline test, statistics, selection rule | **CHANGES-REQUIRED** (A8, A9) |
| Compute plan | APPROVE, no shrink (A10) |
| §4 delivery | APPROVE-WITH-AMENDMENTS (A11) |
| §6 morning report | APPROVE-WITH-AMENDMENTS (A12) |

## 2. Binding amendments

**A1 (D4) λ by gradient norm, α in D* units.** Replace the batch-std EMA with a constant per (critic, score mode),
computed once before training (the critic is frozen, so nothing needs an EMA):
`λ = α · D*_ref / (7.5 · G)`, where G = median over the training rows of ‖∇p score(s, p_data)‖₂ (score = Q1 or q_min,
own ĝ), D*_ref = median of the per-(game, layout) D* computed with `budget()` on the **training half** (A in the test,
all rows at delivery), and 7.5 = 15/2 from the BC mean over 15 knobs. First-order reading: at the actor's fixed point
‖π − anchor‖ ≈ α · D*_ref. Grid **α ∈ {0.25, 0.5, 1, 2, 4}** (still 5 values; brackets "half the support gap" to
"well past it"; α = 4 approaches the spec's regime, which the anchor-free arm already covers).
Why: [C] the spec's λ makes the BC term irrelevant for all α (table §0). Per-context centring was considered and
rejected: subtracting q(s, p_data) does not change ∂L/∂θ, only a divisor can, and the divisor that sets the
score/BC trade-off is the score's slope in p, not its spread over contexts. [P] TD3+BC (Fujimoto & Gu 2021, §5)
normalise by mean|Q| only to make α insensitive to the reward scale; the amended λ does that job for a frozen critic
and gives α a unit the selection gate (iv) already uses. Each arm uses **its own critic's G** (the placebo arm uses
the placebo's G; run 1's placebo G is 0.024, so λ is ~35× larger there): real and placebo actors are then compared at
matched displacement, which is the fair comparison for referees that penalise distance. Log λ, G, D*_ref per job.
Test: on a linear critic q = wᵀp the trained own-row actor's mean displacement equals α · D*_ref within 10 %.

**A2 (D3) no B information in anything the actor or its controls choose.** In the offline test: top-set pools,
nearest-anchor targets, projection anchors (D8) and λ (A1) use A setups / A rows only; B contexts are scored against
A setups of their (game, layout) at the B row's state. The tanh box is A's support box (`fits[0].support` of the A
fit), not the round-E box. Only the evaluation side (referees, D*, distance-to-B-support) uses B, as in C3.

**A3 (D3) top-set definition, made complete.** Top set of a row = the top ⌈25 %⌉ of the unique A setups of its
(game, layout) by the arm's own critic score at that row's state, with at least 5; if the cell has fewer than 5 unique
setups, pool the same layout across games (scored at the row's own ĝ); if still fewer than 5, use all available. The
placebo arm ranks its top set with the **placebo** critic (everything critic-derived is swapped; otherwise real-critic
information leaks into the control). Precompute per run as index arrays (rows without style share one ranking per
cell). This makes the λ = 0 real-vs-placebo pair the cleanest number on B1: "does the critic rank real setups
better than its guard does" — report it as such.

**A4 (D6) inputs.** Feed the state exactly as the critic sees it (s̃ from the fit's style transform, ẑ from its
track scaler, ĝ) with **no extra z-scoring**: s̃ and ẑ are already standardised, and 95 % of training rows have
s̃ = 0 (no style), so a training-row z-score would shrink the std and inflate the 536 style rows. One scoring path
for training and evaluation (the `_Jtorch`/`Scorer` semantics, Barcelona head included), with a test that it equals
`C3Bundle.critic(...)` on the delivered bundle to 1e-6. Critic parameters frozen; test that they are bit-identical
after a training job.

**A5 (D7) uniform ĝ.** Keep 50 % uniform copies per batch. Uniform copies use the same λ (A1, G from own ĝ). Evaluate
uniform ĝ for the placebo actor too, so the uniform-ĝ result has its own paired placebo control.

**A6 (D2) placebo asymmetry, stated not fixed.** The stored placebo is a critic 3 (no critic-1 fine-tune, no style),
the real arm a critic 1. Same asymmetry as C3; it can only make the placebo weaker on style rows. State it in §7 of
the results; no refit tonight.

**A7 (D8) feasibility.**
(a) K_ref = median over the training rows of `knob_feasibility(p_data)` (state the number); keep weight 10.
(b) Add a differentiable lift penalty with the same form, weight 10 on relu((c_l − CL_MAX)/CL_MAX)² per axle, built
from `ocd_lap.aero_map.aero_coefficients` and the module constants (imported, never copied), mirroring the
`lift_warnings` formula. Reason: the lift corner (aero_level 1, front share and ride heights at their minima) is a
box corner, and the probe shows anchor-weak actors live on box edges. Test: sign agreement with
`lift_warnings(Setup(...))` on all 32,768 support-box corners and on every data row.
(c) At inference `lift_warnings(Setup(**denormalised knobs))` and `knob_feasibility` are the authority. Bisection
from π(s) toward its nearest top-set anchor (A setups in the test): 20 halvings, always return the feasible end.
Assert the anchor is feasible; if not, take the next-nearest.
(d) Gate (iii) counts both constraints before projection.

**A8 (§3) held-out persons for selection vs report.** 23 arms × the same referee measure on the same contexts is a
winner's-curse setup; the paired gates at one-sided 2.5 % would also pass ~0.6 null arms by chance if independent.
Fix without new runs: hash each person once (`seed_of('a1split', person)`, fixed across runs) into SEL / REP (50/50).
The 500 C3 contexts per run stay as they are (keeps the pairing with the C3 ascent / lookup npz). Selection rule
(gates i–v, primary, ties) is evaluated on **SEL** contexts only; every number reported for the winner (primary,
gates, CIs, controls) is recomputed on **REP** contexts. Winner confirmed iff gates (i) and (ii) also hold on REP;
otherwise it is still delivered but labelled "selected, not confirmed". Report SEL − REP for the winner (shrinkage).
Expected CI widening ×1.4; C3's T0|E vs placebo CI [0.016, 0.025] suggests enough power.

**A9 (§3) selection rule edits.**
- (ii) random control: per arm and context, a straight-line random direction from p0 with the **same length**
  ‖π(s) − p0‖, same box clip and the same D8 projection (C3's random walk is not distance-matched to an actor that may
  jump to another setup). The C3 random-walk gain stays as a reported row.
- (iv) distance: per context, nearest-neighbour distance of the projected output to the unique B setups of its
  (game, layout) divided by that context's D*; median ≤ 1.
- new (v): uniform-ĝ primary point estimate > 0 and > the same arm's uniform-ĝ placebo point estimate (point, not CI:
  deployment-mode sanity, not a second significance test).
- Ties (CI of the difference on SEL includes 0) → **smaller α** first (a tie means the extra distance bought nothing
  the referees can confirm; the referees are unreliable away from B data and A2 starts from this point), then Q1 over
  q_min, then top-set over own-row. The anchor-free arms and the λ = 0 arm are references, not in the pool; the λ = 0
  top-set arm remains the fallback.

**A10 compute.** 460 jobs (23 × {real, placebo} × 10). Measured ~0.7 ms/step → 20k steps ≈ 15–25 s; with top-set
precompute, referee scoring on 500 × {own, uniform} contexts, controls and IO, budget ≤ 60 s/job ≈ 7.7 core-hours;
on 8 workers (4 P + 4 E cores, ~6 effective) ≈ 1.3 h. Keep 20k steps and the full grid. Log objective, displacement
/ D*_ref and box-edge share at steps 5k / 10k / 20k for one run's jobs (convergence evidence). Run the 2 smoke jobs
(one real, one placebo, run 0, 2k steps) and the timing before launching the grid; if a job exceeds 120 s, cut steps
to 10k for all arms (the probe was converged at 4k), not the grid.

**A11 (§4) delivery.** Recompute G and D*_ref on the delivered bundle and all round-E rows (same α semantics); record
both in the actor meta. Sim round trip with `car='sf70h_f1'` from the f1 worktree on the path (sim compliance issue 4:
the default path's branch has no sf70h_f1). Report `lsd_lock_coast` outputs per proposal with the note that OCD
ignores it (compliance issue 2; Ibrahim's call, no action).

**A12 (§6) add to the morning report.** (1) λ calibration: realised median displacement / D*_ref vs α, real and
placebo. (2) Guard share: cosine between real and placebo ∇p q at data rows and at the winner's outputs, and the
λ = 0 real-vs-placebo top-set result (A3). (3) SEL vs REP for the winner. (4) Uniform-ĝ results as a headline
(deployment mode). (5) Barcelona subset of the B contexts (n stated, small-n caveat). (6) Hard rule at the actor's
outputs: per-knob mean |∂q/∂p_k| at π(s) > 1e-6 for all 15. (7) Provenance: data build was made from a dirty tree
(compliance issue 5); say so next to every number.

## 3. Risks to watch (metric that reveals it)
- Anchor inactive / collapse to the box: box-edge share and displacement / D*_ref per α; arms with different α
  but equal outputs (pairwise mean ‖π_α − π_α'‖ ≈ 0).
- Actor follows the guard, not setup knowledge: real − placebo primary at matched α; cosine(real ∇q, placebo ∇q);
  λ = 0 real-vs-placebo.
- Winner's curse: SEL − REP gap of the winner; REP gate failures.
- Style overfit (536 style rows in A): primary on B style rows vs actor output spread across styles at fixed track
  (if outputs ignore s̃, style personalisation is absent — report, not gate).
- Uniform-ĝ degradation: uniform − own-ĝ primary per arm.
- Lift / K_b: penalty-active rate, pre-projection infeasible rate, projection distance.
- Seed disagreement at delivery: between-seed distance in D* units (> 1 D* → the K-head question goes to A2).

## 4. Questions for Ibrahim (morning, not blocking)
- None new. Existing calls the report must surface: QA B1 (T0|E placebo bar; the gradient-norm measurement in §0
  adds to it), the lift clamp (A7 handles it in the actor; whether to shrink the box is his), the coast-lock knob.
