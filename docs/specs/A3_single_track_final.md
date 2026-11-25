# A3: finalize the setup agent on one track (Barcelona, driver R6b)

Status: APPROVED with Ibrahim's answers (§0), 25 Nov 2026. Target branch: one consolidated branch (§8). Worktree read: `a2-pilot`.
Labels: [F] formulation or Ibrahim's decisions, [C] code or data checked for this spec, [L] literature, [J] architect judgement.
Ibrahim's 25 Nov decisions (single track, driver R6b, headline label, success bar) are fixed and not reopened.

## Questions for Ibrahim (real decisions only)
1. **Fine-tune length and snapshot rule** (OPEN §11 #8; changes A2 decisions 0.2 / 0b.2). Proposal: one fixed length K*
   for every setup, picked by the S1 rule. Drop the det-episode snapshot selection. Use 10k if 10k and 20k tie. OK?
2. **"Noticeable improvement" bar.** Proposal: the RL final setup beats **lookup02** by a paired mean of
   **≥ 0.40 s (0.46 %)** over the 10 fresh seeds, with the lower 95 % bound > 0. The result vs the fine-tuned R6b native
   setup is reported but not gated. Alternatives: 0.33 s (the A2 margin), or ≥ 1 % vs native (about 0.87 s). From the
   A2 numbers that last one would fail today (≈ 0.86 %). Please confirm the bar and the reference.
3. **"Matches CMA-ES" margin.** Proposal: non-inferiority with δ = 0.15 s (one-sided 95 %). Confirm δ.
4. **Budget.** Proposal: B = 48 driven evaluations per optimiser run (6 batches of 8) and 3 independent repeats per
   method. The whole stage then takes about 16 Mac-hours at K* = 10k, or 23 h at 20k. Alternatives: B = 64 (CMA-ES
   gets 6 generations, not 4): +4 h at 10k, +6 h at 20k. Or 5 repeats (search plus final evaluation): +8 h at 10k, +13 h at 20k.
5. **Fair start.** Proposal: every method gets the same first batch (the top-8 real game setups by the C3 critic) and
   the same initial step size. Only the RL agent also uses the game critic q1 feature, the A1 actor and QSS laps
   (QSS-CMA also uses QSS). Is that the comparison you want?
6. **OPEN §11 #4 (OCD fidelity).** The A2 winners sit at the front ride-height lower bound (20 mm). OCD's ride-height
   aero is a PLACEHOLDER linear map: lower is always more downforce, with no drag cost and no floor contact. Most of the
   camber gain comes from the AV-21 MF5.2 camber thrust, with no camber change in roll. Should A3 keep the bounds and
   report this as a caveat (recommended), or restrict ride height and camber?
7. **OPEN §11 #1.** A3 uses the 15 critic knobs: 16-knob list minus the 3 dampers, plus the 2 diff locks. Coast lock
   has no OCD effect. Confirm the 15 knobs for A3.
8. **OPEN §11 #8, λ.** Setup loss (2) has λ·F(p). A2 used λ = 0 (lap time only). Confirm λ = 0 for A3.
9. **Actor objective.** It stays on Q1 (C3 §0c). Pessimism is applied when candidates are selected (S4). If the S4a
   replay shows that ascending the ensemble LCB works better, do you want the actor switched? (Recommendation: no
   switch in A3. Report it.)

## 0. Ibrahim's answers (25 Nov 2026)
| Q | Answer |
|---|---|
| 1 | Yes. One fixed fine-tune length K* for every setup, no snapshot selection, 10k if 10k and 20k tie. |
| 2 | Provisional: ≥ 0.40 s vs lookup02, lower 95 % bound > 0. Ibrahim may change it until the S4 manifest is hashed. |
| 3 | Provisional: δ = 0.15 s. Same freeze point as Q2. |
| 4 | No extra hours. Lead picks the cheapest defensible plan (below). |
| 5 | Yes. |
| 6 | Keep the bounds; report the placeholder ride-height aero and camber physics as a caveat. |
| 7 | Yes, 15 knobs. |
| 8 | Yes, λ = 0: lap time only. |
| 9 | Actor stays on Q1. No switch in A3; the S4a result is reported. |

**Reduced budget (Q4), replaces the method list in §5 and the totals in §2:**
- Driven search methods: RL agent, CMA-ES (driven), local random search (the best A2 arm). B = 48, 3 repeats, shared batch 1 (= game lookup baseline).
- QSS-CMA: QSS search only (free), then its top-4 by QSS get 2 driven seeds each (8 jobs per repeat), not a 48-job run.
- TuRBO-1 BO restored (Ibrahim, 25 Nov, after the CMA-ES research: CMA-ES alone is a weak bar at 48 evaluations).
- Dropped: the global random floor.
- S4: 3 × (8 + 4 × 40 + 8) = 528 jobs, about 6.6 h at K* = 10k.
- S5: up to 22 setups × 10 seeds, about 2.8 h.
- Whole stage: about 12 Mac-hours at 10k.

**25 Nov, Ibrahim (after clarifying that "no hours" meant inference time, not experiment compute):**
- 5 repeats per method, not 3.
- Headline: each method's best-so-far setup after 0, 8, 16, ... 48 driven setups (curves), and the number of driven
  setups each method needs to reach the "noticeable" bar.
- Also report the RL agent's zero-driven-setup guess (game critic + A1 + QSS only, one forward pass).
- §5-§7 to be amended by the architect accordingly.

**CMA-ES settings after `docs/research/A3_cmaes_small_budget.md` (replace the CMA-ES row in §5):**
- `seed = repeat + 1` (pycma treats seed 0 as "use the clock").
- σ0 = 0.09 per knob stays. In 15-D its expected step norm is 0.09·√15 ≈ 0.35, the same as the RL trust ball r0 and
  the local random search step. A2 moves of norm 0.3–0.45 changed driven laps by −1.1 to +0.75 s, well above the
  0.20 s noise. The research note's "≤ 0.1 s" estimate read 0.09 as a step norm.
- popsize 8 (default 12; deviation stated), default BoundTransform, no noise handler, no elitism.
- x0 = best batch-1 setup; batch 1 is not told to CMA-ES as a generation.
- Exactly 4 ask/tell cycles (maxfevals 32); ignore `es.stop()`.
- Batch 6 candidates also include `es.result.xfavorite` (the final mean).
- Reporting with 3 repeats: every run, median and range, gaps in s next to the 0.20 s noise; no significance test
  across repeats. The claims rest on the S5 paired re-evaluation of each final setup.

## 1. Evidence checked for this spec
| check | result | label |
|---|---|---|
| R6b native-setup fine-tuned control | **Not measured.** The R6b lists (`r6b/lists/benchmark.json`, `r6b_local`, `r6b_holdout/lists/*`) contain no native-setup job. Only a frozen probe exists: `r6b_native_probe/r6b_best_aided.json`, 7/8 clean, first-7 mean 87.03 s, det episode 3/5 flying (off track at 3967 m). | [C] |
| Det completion per snapshot, all 40 R6b fine-tunes (22 benchmark/screen + 18 hold-out) | 10k: 31/40 full; 20k: 9/40 full. Hold-out alone: 10k 17/18, 20k 6/18. The "3/3 full" in `a2_round2.md` is after selection. | [C] |
| Selection-episode failures | At 20k, 20/40 selection episodes end at about 1,060 m; at 10k, 3/40. 1,060 m lies between U1 (737–990 m, split 930 m) and U2 (1,131 m). That is the straight after the T2 exit, outside every line-penalty window. | [C] |
| Stochastic-lap failures (325 laps, R6b) | 28 near 4,100 m, 13 near 850 m, **2 near 1,050 m**. So the 1,060 m failure is mostly a det-policy failure. The headline label is barely affected. | [C] |
| Kept snapshot mixes K across setups | Hold-out: pert4 kept 20k on seeds 15–16 (7 clean in 12 and in 9 attempts) and 10k on seed 17 (7/7). lookup02 kept 10k on all three. So the pert4 vs lookup02 gap mixes fine-tune lengths. | [C] |
| Fine-tune cost | 10k snapshot at 62 s, 20k at 164 s (grad updates 2,440 vs 7,440; nothing is trained before 5,120 transitions). Mean job wall 394 s at cap 6. 18 jobs took about 20 min, so about 55 jobs/h. | [C] |
| Frozen R6b labels (no fine-tune, eval seeds 0–6) | native 87.03, a1_median 87.09, lookup02 86.60, r3_prop02 86.61, pert4 86.40 s. Fine-tuned means (seeds 12–17): lookup02 86.57/86.79, pert4 86.20/86.30, a1 86.66/86.77. The fine-tune adds little near native and about 0.35 s for the far A1 setup. | [C] |
| Knob bounds of the best setups | pert4, the 1.4× direction setup and the residual actor all sit at **ride_height_front 20 mm (lower bound)**. lsd_lock_drive is at 1 (as is native). Front camber is about −3.6° (bound −4). | [C] |
| QSS attribution, native → pert4 (QSS −1.41 s; 84.738 → 83.331 s) | camber −0.83 to −0.94 s; ride height + rake −0.44 to −0.73 s (front height 35 → 20 mm alone: −0.35 s); aero level/share −0.08 to +0.17; brake bias +0.10 to +0.14 (QSS prefers native 0.58); springs/ARB ±0.02; toe ±0.08; diff 0.000. Ranges = "add to native" vs "remove from pert4". | [C] ran here |
| QSS attribution, lookup02 → pert4 | QSS **+0.11 s slower** (83.225 → 83.331). The aero cut (0.64 → 0.55) costs +0.33 s. Ride height/rake −0.08, brake bias −0.05, rest ≈ 0. The residual actor is 83.60 s in QSS. Driven, both are 0.4–0.5 s **faster** than lookup02. So the gain beyond lookup02 goes against QSS. It points to a driver–setup effect: aero and brake bias moved back toward R6b's native 0.50 / 0.58. | [C] ran here |
| OCD ride-height aero | `ocd_lap/aero_map.py`: PLACEHOLDER, CzA +2 % per cm below the 35/85 mm reference, CoG height follows ride height. `ride_height.cpp`: lift is polynomial in ride height (only linear terms set), clamped to [0, 5]. Drag `c_d` is constant. No floor/plank contact. Packers sit at a fixed 0.1 m gap. So lower ride height and rake are monotone gains, limited only by the bound, balance and the lift clamp. | [C] |
| OCD camber | `mf_52.cpp`: camber enters lateral force (PVY3 −0.97 camber thrust, PKY3 −0.6, PDY3 0.1). There is no camber term in pure longitudinal force. Combined-slip RBX3 = 0. The sf70h_f1 overrides do not touch PVY3. README: "no camber change with travel". No tyre temperature or wear. | [C] |
| Branches | `actor-a1` contains `critic-c3`. `a2-pilot` = `sf70h-f1` + 12 commits and imports `rlsetup.critic` from the actor worktree through a path hack (`rlsetup/a2/critic_link.py`, `config.ACTOR_WORKTREE`). `git merge-tree a2-pilot actor-a1`: 44 conflicting files. actor-a1 carries older `rlsetup/driving`, `assetto` and docs. | [C] |
| Optimiser libraries in `.venv` | `cma`, `sklearn`, `botorch` missing. `scipy` 1.18 present. `rlsetup/a2/critic2.py` has an ARD-RBF GP without predictive variance. | [C] |

## 2. Steps, compute and acceptance
Throughput assumption [C]: 50 jobs/h at 8 processes with the current 20k protocol. About 80 jobs/h with a fixed 10k
protocol and no selection episode. Re-scoring a stored snapshot (7-in-30 + det) takes about 1.5 process-min.

| step | content | Mac wall-hours (8 proc) | acceptance |
|---|---|---|---|
| S0 | consolidation (§8); do it first so S3–S4 code lands on one branch | ≈ 0.2 (tests + 1 bit-identity job) | tests green; one A2 hold-out job is bit-identical on the new branch; no path hack |
| S1 | R6b measurement protocol (must-fix 1) | ≈ 1.0 | D-1..D-3 done; K* rule applied; Ibrahim confirms K* (Q1); gate σ_seed(native) ≤ 0.30 s, native clean rate ≥ 0.85 |
| S2 | sanity check of the best setups (must-fix 2) | ≈ 0.4 | knob/bound table, QSS and driven attribution; §11 #4 items reported (Q6) |
| S3 | baselines + A3 QSS batch + smoke (must-fix 3) | ≈ 1.0 (smoke) | unit tests (budget accounting, seeds, shared batch 1, determinism given seed); smoke B = 16 for all methods |
| S4a | critic replay test (offline) | ≈ 0.2 CPU | aggregator fixed by the pre-registered rule |
| S4 | 3 hands-off repeats of all methods, B = 48 | ≈ 15.7 (20k) / 9.8 (10k) | manifest hashed and committed before launch; 0 human steps; all 6 methods × 3 repeats complete |
| S5 | pre-registered final evaluation (must-fix 5) | ≈ 5.0 (20k) / 3.1 (10k) | 25 setups × 10 fresh seeds; analysis exactly as §7 |
| total | | ≈ 23 h (20k) / ≈ 16 h (10k) | |

## 3. S1: measurement protocol pinned for R6b (must-fix 1)
Diagnosis. It is cheap and mostly re-scores stored snapshots. Every job dir has `policy_10k.pt` and `policy_20k.pt`.
- **D-1 (re-score, no new fine-tune).** For all 40 R6b jobs, score the snapshot that was *not* kept with the same
  7-clean-in-30 rule. Add frozen labels for the 8 setups that lack one. Per job, report L_0 (frozen), L_10k, L_20k,
  det completion, and failure positions.
  It answers: (a) the mean paired L_20k − L_10k; (b) the Spearman of setup means under fixed-10k, fixed-20k and selected;
  (c) the fine-tune gain over frozen vs distance to native; (d) whether the 1,060 m failure shows up in stochastic laps.
- **D-2 (trend, new).** Fine-tune 30k with a snapshot every 5k, each scored (7-in-30 + det). Setups: native, lookup02,
  pert4, A2 residual actor, a1_median. Seeds 18 and 19. 10 jobs.
  Logs: from `report_trace`, e(s), speed and edge clearance on 990–1,131 m; training-episode failure positions; the
  policy's mean-action drift from R6b on a fixed state set.
  Key question: does the lookup02 − pert4 gap shrink as K grows? If it shrinks, part of the A2 gain is an adaptation gap,
  not a setup effect (§1, QSS row).
- **D-3 (control).** R6b native setup, same protocol, seeds 12–17 (6 jobs), plus D-1 re-scoring. This gives the R6b
  control mean and σ_seed(R6b). It also pairs with the existing lookup02 / pert4 seeds.

Decision rule for K* (pre-registered; Ibrahim confirms per Q1):
1. Label = 7-clean-in-30 stochastic mean at **one fixed K*** for every setup. No per-setup snapshot choice.
2. K* = the smallest K in {10k, 20k} that meets all three:
   - (i) the a1_median label is within 0.05 s of its best K (adaptation done for a far setup);
   - (ii) the stochastic clean rate is ≥ 0.85 on every D-2 setup;
   - (iii) the Spearman of setup means at K vs at the best K is ≥ 0.8.
   If both meet them, take 10k (1.7× cheaper). If neither does, stop and report.
3. The det episode is reported at K* only. It decides nothing (Ibrahim's decision 3). The selection episode is removed.
4. K = 0 (frozen) is measured as a diagnostic only. The formulation says each setup gets a light fine-tune [F].
5. The R6b native control at K* is in every comparison: D-3 now, and on all 10 final seeds in S5.
   Search labels stay in seconds, so the optimisers need no online control.

## 4. S2: sanity check of the best setups (must-fix 2; report only, §11 #4)
- Table: native, lookup02, pert4, 1.4× direction setup, residual actor, and later every A3 final pick. Per knob: value,
  bound, distance to the bound, and which OCD parameters change (`setup_map.applied_diff`).
- QSS attribution by knob group, both directions, as in §1, for every final pick.
- Driven ablation at K*, 3 seeds each (9 jobs): pert4 with (a) camber at native 0/0, (b) ride height 35 mm and rake
  50 mm, (c) aero level and brake bias at lookup02's values. This splits the driven gain into a model-artefact part
  (a, b) and a driver-familiarity part (c).
- One QSS-CMA-ES run (2,400 QSS laps, about 25 process-min) to show where a driver-free optimum goes. Expected: ride
  height and rake toward their lower bounds.
- Report what OCD does and does not model (the §1 rows on ride height and camber). Do not change bounds (Q6).
  Coast lock: kept by the hard rule, and its value is logged as noise.

## 5. S3: baselines at equal driven budget (must-fix 3)
Common rules for every method [J]:
- **Budget.** B = 48 driven evaluations = 6 batches of 8, where one evaluation = one (setup, fine-tune seed) at K*.
  - Batch 1 is the same for all methods: the top-8 feasible real game setups on the Barcelona layouts by C3 critic q1
    (median style, uniform ĝ), the A2 round-1 lookup rule. It is run once per repeat and shared.
  - Batches 2–5 (32 evaluations) belong to the method.
  - Batch 6 is confirmation: the method's top-4 reliable setups by label get 2 more seeds each. The final pick is the
    best mean of 3 labels.
- **Seeds.** Repeat r, evaluation index j uses fine-tune seed 1000 + 100 r + j, for every method (common random numbers
  by index). The final seeds 900–909 are never used in search.
- **Start and step size.** The start is the best batch-1 setup. The initial typical step is about 0.35 in normalised
  15-D norm for every local method (RL r0 0.35; CMA σ0 0.09 ≈ 0.35/√15; local random σ 0.09; TuRBO L0 0.32 in [−1, 1]
  units). Why: A2 moves of 0.3 from R5 lost 0.26 s, while moves of 0.45 from lookup02 gained. [C]
- **Feasibility.** As A2 (K_b ≥ 0, translator and lift warnings). An infeasible point is bisected toward the method's
  incumbent. Repairs and duplicates (< 0.02 from an evaluated point) cost nothing and are re-proposed.
- **Unreliable labels** (< 7 clean in 30) get no number, per A2 decision 0.1. CMA-ES ranks them last. GP and critic
  regressions exclude them. They count against the budget.
- **QSS** laps are free (not budget) and open to any method designed to use one: RL and QSS-CMA. Black-box baselines
  do not use QSS. The report says so.

| method | definition |
|---|---|
| CMA-ES, driven | pycma, popsize 8, σ0 0.09, mean0 = batch-1 best, bounds [−1, 1], seed = repeat. Batches 2–5 = 4 generations. |
| BO, driven (TuRBO-1 + GP) | ARD GP on the run's reliable labels (standardised, learned noise). Trust region centred on the best posterior mean, L0 0.32, ×2 / ×0.5 on 3 successes / 2 failures, restart below 0.04. Batch of 8 by Thompson sampling on 4,096 Sobol points in the region, as TuRBO does [L, Eriksson et al. 2019; defaults to verify, §10]. numpy/scipy, extending `critic2.GP` with predictive variance. |
| local random search | 8 Gaussian perturbations (σ 0.09 per knob) of the current incumbent per batch. This is the A2 "pert" arm, the best arm in A2 [C]. |
| QSS-CMA → driven | QSS-CMA-ES (popsize 16, σ0 0.09, 150 generations) from the batch-1 best. Batches 2–5 drive the 32 best distinct QSS points (dedupe at 0.1) in QSS order. |
| game lookup | Batches 2–5 take the next real setups by q1 rank (layouts `spain`, `spain_pre2023`). If fewer than 32 remain, the rest go to re-seeding the current top by label (successive halving). |
| global random (floor, 1 repeat, 40 evaluations) | uniform in the C3 support box, feasible. Reference only. |
| RL setup agent | §6. |

Repeats: 3 per method (Q4). The search phase costs 3 × (8 + 6 × 40) + 40 = 784 jobs.
A3 QSS batch [J]: build it again by rule with no driven information, because the A2 batch was dense around R5-driven
winners. Contents: one-knob sweeps ±0.15 / ±0.3 around native and the 8 lookups, A1 outputs, 200 space-fill points.
About 1,000 points, about 10 process-min, hashed before S4.

## 6. S4: pessimistic critic and one hands-off pipeline (must-fix 4)
**S4a: replay test (offline, before S4).**
- Data: A2 R5 rounds 1–3 (forward folds: train on rounds before k, score round k's 18 new setups) and the R6b
  S1/S2 jobs (leave one setup out).
- Arms: Q1 (twin 0), q_min, ensemble mean, mean − k·std with k ∈ {0.5, 1, 2}, nearest measured setup, local ridge
  (A2 local actor model).
- Metric: top-3 regret (measured label of the picks minus the best available), then Spearman.
- Rule: the default (mean − 1·std) stays unless one arm has lower top-3 regret on both R5 folds and on the R6b LOO.
  The rule can change only the selection aggregator, not the actor's objective (Q9).
- Why: twin 0 ranked round-3 new setups at −0.14, twin 1 at +0.24, the twin mean at −0.04 and the nearest neighbour
  at +0.51 [C, a2_round2.md]. With 18 setups per fold the evidence is thin, so the default needs a clear win to move.

**Critic.** The A2 residual two-head (shared 2×64 body → QSS head; driven = QSS + residual). Inputs: p (15) and the
z-scored game q1. Ensemble of M = 5. Each member uses its own init seed and its own bootstrap of the driven rows; QSS
rows are shared (A2 B8; Pearce et al.).
Interface (C3 §0c): `forward(state, action) -> (q1, q2)` = members 0 and 1, `Q1(state, action)`, plus
`members(state, action) -> (5,)`. The state is constant here (Barcelona, median style, uniform ĝ).

**Pessimism** [L via `critic_for_td3_actor.md`]:
1. Selection score LCB = mean − 1.0·std over the 5 members (on q = −lap). EDAC Eq. 3 puts the min of 5 at about
   mean − 1.19 σ; twin-min is only about 0.6 σ. Coste et al. 2023: pessimistic ensembles cut over-optimisation.
2. Hard trust ball around the incumbent, r0 0.35, ×1.5 if the batch improves on the incumbent by more than σ_seed,
   else ×0.5, kept in [0.1, 0.7] (TuRBO, Eriksson et al.; A2 B12).
3. Refit after every batch (Gao et al. §4.3; Fannjiang & Listgarten).

COMs is not the default. It adds τ and inner-ascent settings, and ~50 driven rows cannot tune them (COMs Eq. 4 was
tuned on large offline sets). It is only an arm in S4a. [J]

**Actor** (TD3 alignment kept).
- A1 encoder frozen, residual head as in `scripts/a2_local_actor.py`.
- New change: it is trained on **Q1 of this critic**, not on the local ridge model used in A2. The A2 actor did not
  follow Q1, which broke §0c.
- Loss = −λ·Q1 + BC to anchors (top 25 % reliable, at least 3), A1 D4 λ calibration, α = 1.
- Then projection into the trust ball and feasibility repair. One output per anchor, dedupe at 0.1.

**Per batch (2–5), fully automatic.**
1. Add QSS sweeps ±0.1 around the run's top-3.
2. Refit the ensemble.
3. Update the actor.
4. Candidates = actor outputs + 256 perturbations of the incumbent inside the ball.
5. Rank by LCB. Take up to 4 actor outputs, then fill to 8 by LCB. The actor's output at the incumbent anchor is
   always in the batch.

Batch 6 = the common confirmation rule. The production output (one actor forward pass at the end) is logged and goes
into S5.
Logs per candidate: Q1 claim, ensemble mean/std, LCB, distance to the nearest measured setup, projection flag.
Claimed vs measured is reported per batch and decides nothing.

**Hands-off run.**
- One command per repeat runs all methods, batch by batch, on one 8-process scheduler. Each method's state is saved
  after every batch so the run can resume.
- Results are cached by (setup, seed) hash. That is exact because jobs are bit-identical (A2 A4/B18).
- A crashed job is retried once with the same seed; if it fails again it counts as unreliable.
- No stop rule (fixed budget). No human step until S5.

## 7. S5: pre-registered final evaluation (must-fix 5)
Fixed and hashed into the S4 manifest before any S4 job runs.

**Setups** (up to 25):
- each method × repeat final pick (18);
- the RL production output per repeat (3, if different from the pick);
- references: R6b native control, lookup02, pert4, the A2 residual actor.

**Seeds and label.** Fine-tune seeds 900–909 (10), all paired by seed. Label as S1 (K*, 7-clean-in-30). Det laps
reported.

**Why 10 seeds.**
- Label seed noise ≈ 0.20 s (R5, 30 dof). R6b paired differences for nearby setups have sd ≈ 0.15–0.20 s (hold-out
  deltas); the independent worst case is √2 × 0.2 = 0.28 s.
- At n = 10 the 95 % half-width is 0.12–0.20 s. That resolves the 0.40 s bar and roughly the 0.15 s non-inferiority
  margin.
- n = 8 widens this by about 12 % for 20 % less cost. Between-repeat variance, not seeds, limits the method comparison;
  3 repeats is the weak point and is stated.

**Analysis.**
- Per setup: mean over labelled seeds, the clean rate and the number of unlabelled seeds. Two or more unlabelled seeds
  out of 10 = "unreliable": the setup cannot meet the bar.
- Per method: the mean over repeats of the per-repeat means.
- Contrasts, paired by seed: RL vs each method, RL vs lookup02, RL vs native.
- Interval: two-level bootstrap (repeats, then seeds within), 10,000 draws. Per-repeat paired-t intervals are shown
  alongside.
- **Success** = both of:
  - (a) RL non-inferior to CMA-ES driven: lower 95 % bound of (CMA − RL) > −0.15 s;
  - (b) the bar in Q2, pooled, and the point estimate ≥ 0.40 s in at least 2 of 3 repeats.
- Secondary: best-confirmed-so-far vs evaluations used, and the evaluations needed to reach lookup02 − 0.33 s.

## 8. S6: consolidation of critic-c3, actor-a1, a2-pilot (must-fix 6)
- New branch from `a2-pilot`. Do not merge `actor-a1` whole (44 conflicts, older driving code).
- Bring in only the paths actor-a1 adds (`rlsetup/critic/`, `rlsetup/actor/`, the C2–C4/A1 scripts, tests, specs,
  results and research notes) with `git checkout actor-a1 -- <paths>`.
- Replace `critic_link.attach` with plain imports. Keep the critic bundle paths.
- Gates: full pytest green; one A2 hold-out job re-run is bit-identical; ocd_first_lap untouched.
- Docs: refresh PROJECT_CONTEXT §4/§7/§11 (dated 25 Oct; C2/C3, A1, A2 and R6b are missing). Add A2/A3 decisions to
  DECISIONS.md. Retire the three worktrees after Ibrahim's OK. Commits follow Ibrahim's git rules.

## 9. Decisions table
| ID | decision | reason / evidence | rejected |
|---|---|---|---|
| E1 | Fixed K* for all setups; no det-based snapshot selection (Ibrahim confirms, Q1) | 20k det completion 9/40 vs 31/40 at 10k, failing at one point (1,060 m) that stochastic laps rarely hit (2/325). Selection mixes K across setups (pert4 hold-out) [C]. A2 A5 already warned that selection is optimistic. | keep "faster of 10k/20k" (setup-dependent K, a confound); label both and take the min (selection bias) |
| E2 | Det episode reported only | Ibrahim's decision 3 [F]. Det fails on a knife edge. | det as tie-break or gate |
| E3 | R6b native control at K* in S1 and on all S5 seeds | Not measured so far [C]. Needed for σ_seed(R6b) and the native contrast. | frozen native as control (A2 B4: never the frozen driver) |
| E4 | S2 reports, never changes bounds | §11 #4 is Ibrahim's [F]. Ride height and camber are placeholder-driven [C]. | clamp ride height or camber now |
| E5 | B = 48, 6 × 8, batch 6 = confirmation | 8 processes; a batch takes one round of the scheduler. Confirmation removes winner's curse (A2: −0.05 to −0.28 s on confirmation) [C]. | best single label as final (optimistic by about 1.9 σ, A2 B15) |
| E6 | Shared batch 1 = top-8 game lookups; same step scale for all local methods | Same information and same locality at the start [J]. The step scale follows A2 move data [C]. | cold start from native (reported only if Ibrahim asks); TuRBO's default L0 (too wide for this landscape, [J]) |
| E7 | CRN seeds by evaluation index; final seeds disjoint | Removes seed luck between methods at equal index [J]. | independent random seeds |
| E8 | Unreliable = no number; rank last or exclude | A2 decision 0.1 (no penalty value) [F]. | a penalty value (contradicts 0.1) |
| E9 | Local random search is the "random" baseline; global random is a 1-repeat floor | In A2, perturbations beat the actor; random global setups mostly fail the 7-in-30 rule [C]. | global random as the main baseline (a strawman) |
| E10 | TuRBO-style BO in numpy/scipy | 15-D, 48 evaluations, batch 8: trust-region BO is the standard local BO [L, Eriksson 2019]. No new dependency stack. | BoTorch (heavy dependency); global GP-EI (A2 GP CV R² 0.49–0.71 [C]) |
| E11 | Critic = 5-member bootstrap ensemble, TD3 interface kept; pessimism = LCB k = 1 at selection + trust ball | Round-3 twin 0 ranked new setups at −0.14 [C]. EDAC Eq. 3, Coste et al., Design-Bench Table 2 [L]. | twin-min only (≈ 0.6 σ, mild); COMs default (untunable on ~50 rows) |
| E12 | Actor ascends Q1 of the A3 critic (not the local ridge) | C3 §0c [F]. A2's actor followed a ridge model. | LCB ascent (Q9, needs Ibrahim) |
| E13 | A3 QSS batch built again with no driven information | The A2 batch was shaped by R5-driven winners [C], which favours RL. | reuse the A2 batch |
| E14 | 10 final seeds, two-level bootstrap, pre-registered | §7 numbers [C][J]. | 3–5 seeds (A2 practice; half-width > 0.3 s) |
| E15 | Consolidate by path checkout, not merge | 44 conflicts; actor-a1 has older driving code [C]. | full merge |

## 10. Risks to watch
| risk | metric |
|---|---|
| the gain is placeholder physics | share of final picks at the ride-height bound; S2 ablation (a)/(b) share of the gain |
| the gain is an adaptation gap, not a setup effect | D-2: lookup02 − pert4 gap vs K; label(K*) − label(frozen) vs distance to native |
| per-setup QSS shaping biases the fine-tune | Spearman of (driven − QSS) vs max \|v_qss − v_qss,native\| |
| fine-tune drift or collapse | det completion and stochastic clean rate per snapshot; mean-action drift |
| critic exploitation | claimed − measured per batch; ensemble std at picks; projection rate |
| winner's curse | single label minus 3-seed confirmed mean of the top-4 |
| R6b noise larger than R5 | σ_seed(native, D-3); gate 0.30 s |
| method ranking set by one lucky repeat | per-repeat contrasts; the 2-of-3 rule |
| fragile winners | clean rate over the 10 final seeds; unlabelled seeds |

## 11. Needs web-researcher
1. TuRBO-1 (Eriksson et al., NeurIPS 2019): defaults for L_init, L_min, L_max, τ_succ, τ_fail(q, d), ARD scaling of
   the region, Thompson-sampling batch, restart rule.
2. pycma: default popsize for n = 15, bound handling (`BoundTransform` vs penalty), whether an initial point can be
   injected, licence, and whether uncertainty handling (UH-CMA-ES, Hansen et al. 2009) is advised for noisy objectives
   at about 50 evaluations.
3. Published comparisons of CMA-ES vs trust-region BO at 50 or fewer evaluations in about 15-D with noise
   (e.g. COCO/BBOB or the TuRBO paper's benchmarks), to word the expected baseline strength honestly.

## 12. OPEN items this stage touches (not decided here)
§11 #1 (15 knobs, Q7), #4 (OCD fidelity, Q6), #8 (K*, λ, B laps = 7-in-30, Q1/Q8), #5 (no OCP baseline in A3;
stays open), #6 (brake torque 15 kN m for sf70h_f1 is in use; brake bias is a knob). §12: nothing reintroduced. The
C3 style input is constant (median) in A3.
