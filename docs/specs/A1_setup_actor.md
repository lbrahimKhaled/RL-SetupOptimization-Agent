# A1 — TD3 setup actor (offline, against the C3 critic)

Status: APPROVED WITH AMENDMENTS (22 Nov 2026, night). The binding amendments A1–A12 in `docs/specs/A1_review.md` and the lead amendment L1 below override this text where they differ (notably D4 → A1 λ calibration, §3 → A8/A9 SEL/REP split and gates). Ibrahim delegated the decisions in this stage
("I will be sleeping so you will be taking the adequate decision and base your decision with research").
Every decision below is the lead's, with its reason and the alternatives set aside; Ibrahim reviews them in
the morning report and can reverse any of them.

Research: `docs/research/td3_setup_actor.md` (this stage), `docs/research/critic_for_td3_actor.md` (C3).
Critic: C3 winner `T0|E` critic 1 (`docs/results/critic_c3.md`, selection by the TD3 test).

## 0. What this stage does and does not do
- Builds and trains the setup agent's **actor** π(s) → p offline against the frozen C3 critic.
  s = (s̃ style, ẑ track, ĝ game) = `C3Bundle.state(...)`; p = 15 knobs in `KNOB_ORDER`, normalised [-1, 1].
- No simulator in the loop, no critic training, no driving agent. The OCD/AC loop (critic + actor fine-tune on a
  few hundred simulator evaluations, CMA-ES/BO baselines) is the next stage (A2) and needs its own spec.
- HARD RULE (Ibrahim, C3): all 15 knobs are output by the actor and observed by the critic, same units and
  normalisation. No knob is fixed, dropped or masked — including the coast diff lock, which OCD currently ignores
  (sim compliance issue 2; Ibrahim's call, flagged, not acted on).

## 0b. Lead amendment L1 (after review)
The stored placebo critic is a critic 3 while the delivered critic is a critic 1 (review A6). Every arm is therefore
also trained against half A's **real critic 3** (stored in the same fit files). The like-for-like placebo test is
real-critic-3 actor vs placebo-critic-3 actor (same arm, same λ calibration rule); gate (i) of the selection rule
uses this comparison. The real-critic-1 arm remains the delivered candidate and is also reported against the
placebo actor.

## 1. Decisions (lead, delegated)

| # | Decision | Why | Alternatives set aside (why) |
|---|---|---|---|
| D1 | Actor update = TD3's deterministic policy gradient at γ = 0 on the frozen critic: L = −λ·score(s, π(s)) + BC term. No target networks, no delayed updates, no target-policy smoothing, no exploration noise. | With γ = 0 and a frozen critic those components have no function (research §1.2). One-step regularised policy improvement is the matching setting (Brandfonbrener et al. arXiv:2106.08909). | Keeping the full TD3 machinery (adds hyperparameters with no effect). |
| D2 | Critic = C3 winner `T0|E` critic 1 bundle (role td3_q), frozen, queried as Ibrahim decided (§0d C3: g = uniform at deployment). | Selected by the pre-registered C3 rule. | REF TD3-paper layout (tie on primary, 134× more parameters, ineligible); T2|E (lower primary; its q_min ascent 0.029 is the only number above lookup, noted for Ibrahim). **Caveat:** T0|E misses the C3-R17 placebo bar through its off-support guard (QA B1). This stage therefore trains every actor arm also against the shuffled-setup placebo critic and requires the real arm to beat it (§4). |
| D3 | A BC anchor is always on. Two anchor types are tested: (a) **own-row** (TD3+BC: the row's real setup); (b) **top-set nearest** (the nearest of the top 25 % setups of the row's (game, layout) by the critic's score at that row's state; at least 5 setups; BC = min over the set of the squared distance). Plus two in-hull/out-of-hull references: BC-only on the top set (λ = 0) and anchor-free ascent (BC weight 0). | The anchor is the component that matters: removing the actor penalty cost ReBRAC −84 % (arXiv:2305.09836 Table 8); DDPG+BC ≥ AWR in 15/16 settings (Park et al. arXiv:2406.09329). Our data are observational with many mediocre setups, so plain own-row BC pulls toward the context mean; filtered BC helps (Decision Transformer Table 3: 10 %BC 56.7 vs BC 39.5). Min-over-set avoids averaging two good but different setups (multi-modality, research §4). | AWR/IQL/AWAC extraction (stays inside the convex hull, loses to DDPG+BC; kept implicitly via the λ = 0 reference); BEAR/MMD/KL constraints (no gain over MSE anchor in BRAC); SPOT density constraint (needs a CVAE; only if anchors fail); Diffusion-QL (second model class, stochastic, 4–5× cost; 15-D action). |
| D4 | λ scale: score divided by a detached batch standard deviation of score(s, p_data) (EMA, momentum 0.99), times α. α ∈ {0.5, 1, 2.5, 5, 10}, fixed per arm (no adaptive α). BC averaged over the 15 knobs (TD3+BC code convention). | TD3+BC's λ = α / mean|Q| assumes Q is not centred near zero; our q = −J is a % gap to the track median, so mean|Q| measures the median's position, not the slope (research surprise 1). α = 2.5 is TD3+BC's default under the per-dimension-mean convention; the sweep brackets it. | mean|Q| normalisation (wrong for a centred target); adaptive α (BRAC found fixed better). |
| D5 | Score the actor maximises: **Q1** (twin 0) as primary, **q_min = min(q1, q2)** as an arm. Tie → Q1. | Ibrahim asked to build according to the TD3 paper, whose actor ascends Q1; C3 ran its test on Q1 (C3-T6). The research prefers min (small robustness gain, no ablation shows either better); in C3's TD3 test T0|E Q1 0.0206 vs q_min 0.0222 is a tie. Testing both answers it on our data. | Ensemble LCB (needs the 5-member ensemble, report-only in C3; aggregator second-order vs diversity, Eisenstein et al. arXiv:2312.09244). |
| D6 | Architecture: MLP 2 × 256 ReLU, no LayerNorm, input = concat(s̃, ẑ, ĝ) with s̃ and ẑ z-scored on training rows (eps 1e-3), ĝ raw; output tanh mapped affinely into the round-E **support box** (per-knob data min/max, `C3Bundle.support_box()`); Adam lr 3e-4, batch 256, 20,000 steps fixed, PyTorch default init. | TD3 code uses 256-256; TD3+BC Table 4 and ReBRAC Table 10 use 256-wide actors with lr 3e-4; SimBa/BRO found scaling the actor gives no benefit; our output is 15-D. tanh into the support box keeps outputs inside the range of real setups (OCD bounds are wider). | 400-300 (TD3 paper; no reason to prefer for a 15-D output); LayerNorm/bigger actor (no evidence it helps the actor); clipping instead of tanh (zero gradient at the bound). |
| D7 | Training contexts: every training row's state with its own one-hot ĝ, plus (50 % of each batch) the same rows with **uniform ĝ** scored by the critic at uniform ĝ; top-set anchors for uniform-ĝ copies come from the same layout across games. | Ibrahim's deployment query is uniform ĝ (§0d C3). An actor never trained on uniform ĝ would output an untrained interpolation there (research surprise 3). | Training on own ĝ only; scoring uniform copies by the mean of the 5 one-hot critics (a different meaning of "uniform" than Ibrahim's decision). |
| D8 | Feasibility: K_b ≥ 0 (anti-roll bar) as a differentiable penalty during training (weight 10 on relu(−K_b/K_ref)²); at inference, if K_b < 0 or OCD's `translator.lift_warnings` fires, bisect along the segment from π(s) to its nearest top-set anchor (which is feasible) until feasible. Report penalty-active and projection rates. | Kasaura et al. RA-L 2023: penalty + closed-form projection is reliable and cheap. The lift clamp was found by the C3 sim compliance check (issue 1: 6.2 % of support-box corners). | Optimisation layers (cost); reparameterising the constraint (no simple closed form across 15 knobs). |
| D9 | Seeds: 1 seed per (arm, split run) in the offline test (10 runs give the spread); 5 seeds for the delivered actor. All 5 delivered actors' Barcelona proposals go forward as candidates for A2; none is averaged. | Research rec 10: send several candidates to the simulator; averaging outputs averages modes. | K-head actor (research rec 8; deferred to A2 if the 5 seeds disagree strongly). |

## 2. Data and critic fits used
- Contexts: round-E rows (C3 data build), state from `C3Bundle.state` conventions. Training rows only from the
  relevant half (§3).
- Offline test: reuse the C3 TD3 test's 10 person-split runs (halves A/B, roles swapped), its `T0|E` critic-1
  fits on A, its placebo fits on A (p permuted within (game, layout)), its GBT and kNN referees on B (validated
  in C3), its 500 B contexts per run, its distance budget D* per (game, layout), and its per-context Q1-ascent
  and lookup results. Nothing is refitted; actor jobs load these artefacts read-only.
- Delivery: the `T0|E` critic-1 bundle built by `scripts/critic_c3_bundle.py` (all round-E rows).

## 3. Offline test (selection)
Arms (each trained on half A's rows against A's T0|E critic 1):
- anchor ∈ {own-row, top-set} × α ∈ {0.5, 1, 2.5, 5, 10} × score ∈ {Q1, q_min} — 20 arms;
- references: BC-only top-set (λ = 0); anchor-free ascent actor (BC weight 0) with Q1 and with q_min — 3 arms.
For each arm the same configuration is also trained against A's **placebo** critic.

Evaluation on B's 500 contexts (with their real style, own ĝ, and once more with uniform ĝ as a secondary):
- primary: referee gain of π(s) over the row's own setup p0, mean over the qualifying referees (GBT, kNN),
  % lap time (positive = faster), after the D8 projection;
- controls, paired on the same contexts: placebo-critic actor (same arm), C3 random-direction control, C3 lookup
  (best real A setup), C3 per-context Q1 ascent from p0 (→ amortisation gap = actor − ascent);
- diagnostics: claimed gain (critic A), claimed − referee gap, distance to support in D* units (share beyond
  D*), share of knobs within 2 % of a box edge, K_b penalty-active and projection rates, lift-warning rate,
  between-seed spread (delivery only).
- CIs: person-cluster bootstrap with runs as strata (C3 method); QA's note m4 (persons appear in 5 of 10 runs, CI
  slightly narrow) applies and is stated.

**Pre-registered selection rule.** Eligible iff (i) beats the placebo-critic actor of the same arm (paired CI low >
0), (ii) beats the random control (paired CI low > 0), (iii) ≥ 95 % of outputs feasible before projection, (iv)
median distance ≤ D*. Winner = highest primary among eligible arms. Ties (CI of the difference includes 0) →
larger α, then Q1 over q_min, then top-set over own-row. If no arm is eligible: no actor is delivered as
"validated"; the best BC-only top-set actor is delivered as the fallback and the report says so. The comparison
with lookup and with per-context ascent is reported, not gated (C3 showed Q1 ascent ≈ lookup).

## 4. Delivery
- Winner configuration trained on all round-E rows against the delivered T0|E critic-1 bundle, 5 seeds.
- Barcelona (target track, C3 B11/§0b) proposals at uniform ĝ for: the training-median style (s̃ = 0) and the
  styles of up to 8 Barcelona persons spanning the first two style-encoder directions. Output per seed: p
  normalised, knobs in OCD physical units (`knobs.denormalise`), critic q1/q2, distance to support, K_b, lift
  warnings, and the nearest real setup with its distance.
- Actor bundle format: state dict + meta (critic bundle sha256, KNOB_ORDER, support box, input scaler, arm,
  seed, code digest, run provenance).
- Sim round trip (sim-runner): each Barcelona proposal → `ocd_lap.car_setup.Setup` via the public constructor /
  translator → `OCDBackend` accepts it, no clamps, a few constant-input steps stay finite.

## 5. Code layout (rl-coder)
- `rlsetup/actor/model.py` (Actor), `rlsetup/actor/anchors.py` (top-set construction), `rlsetup/actor/train.py`
  (one training job), `rlsetup/actor/bundle.py` (save/load + `propose(track, style, source)`),
  `scripts/actor_a1.py` (offline test jobs, report with the selection rule, final training, Barcelona
  proposals), tests `tests/test_actor_*.py` (output shape 15 in KNOB_ORDER and inside the box; hard rule — the
  critic receives all 15 actor outputs and every knob's gradient reaches the actor; λ normalisation; anchor
  selection; projection returns feasible points; determinism given a seed; resume).
- Reuse C3 loaders and artefacts; no edits to C3 code except imports. No edits to ocd_first_lap.
- Workers ≤ 8, torch threads 1 per worker. Resume by job hash (code digest + config), as in C3.

## 6. Deliverables
`docs/results/actor_a1.md` (tables of §3, the selection, Barcelona proposals in OCD units, sim round-trip
result, limitations), `docs/handoff/A1_coder_report.md`, actor bundles under `runs/actor_a1/`.

## 7. Known limitations (stated in the results)
- The critic is a game-data critic: referee-confirmed gains in C3 are ~0.02 % lap time while the critic claims
  ~0.5 %. An offline actor cannot exceed what the critic and referees can resolve; A2's simulator evaluations
  are the real test.
- The referees share the data's confounding (C3 caveat).
- The deployment style for OCD/AC (the RL driving agent's own style vector) is not computed yet; A1 uses game
  persons' styles and the median style.
