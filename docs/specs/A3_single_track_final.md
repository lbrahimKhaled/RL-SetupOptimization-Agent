# A3: finalize the setup agent on one track (Barcelona, driver R6b)

Status: APPROVED with Ibrahim's answers (§0), 25 Nov 2026. v2: §2, §5–§7 and §9–§11 amended to match §0 (list at the end). Target branch: one consolidated branch (§8). Worktree read: `a2-pilot`.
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

## 0b. Open points for Ibrahim (v2, new)
1. **Gate against TuRBO-1 too?** Success (a) is non-inferiority to CMA-ES (Q3). TuRBO-1 was restored because CMA-ES is
   a weak bar at 48 evaluations. Proposal: report the same statistic against TuRBO-1 and local random search, gate
   only on CMA-ES as decided. Alternative: gate on both CMA-ES and TuRBO-1 (harder to pass; see §7 power note).
2. **Claim rule for "fewer driven setups".** Proposal (§7.4): "RL needs fewer driven setups than method X" is stated
   only if RL's N_bar is lower than X's in at least 4 of the 5 paired repeats and higher in none. Otherwise the
   per-repeat values are shown with no claim. Confirm or name another rule before the S4 manifest is hashed.

**Ibrahim, 25 Nov:** (1) Success = RL matches **or beats** CMA-ES; beating counts as success. Report two tiers:
"matches" (one-sided lower bound of CMA − RL > −0.15 s) and "beats" (lower bound > 0). Gate on CMA-ES only;
TuRBO-1 and local random search are reported with the same statistics (lead's reading; Ibrahim may correct).
(2) Claim rule (replaces the §7.4 proposal): "RL needs fewer driven setups than method X" is stated if RL's N_bar is
lower than X's in **at least 3 of the 5** paired repeats; losses in the other repeats are allowed.
(4) S1 (25 Nov, runs/a2_pilot/a3_s1): rule STOP on (ii) only (single fine-tune seeds collapse the clean rate at both
lengths). Ibrahim chose **K* = 10k** (more stable at T2, 0.96 rank agreement with the A2 labels, 1.7x cheaper; 20k is
0.18 s faster but 25 vs 6 det T2 failures). Bad seeds are handled by the 7-clean-in-30 label.
(5) S4 (26 Nov 17:50Z, Ibrahim, for speed): methods cut to **RL, CMA-ES, TuRBO-1**; local random search and QSS-CMA
dropped mid-run. Their kept results and states were cloned from runs/a2_pilot/a3_s4 into runs/a2_pilot/a3_s4b (new
protocol, same seeds and job ids); dropped methods' partial results stay in a3_s4 for reference only.
(6) S5 (27 Nov, Ibrahim): QSS-CMA is in S5 (its search was complete in a3_s4). QSS-CMA r4 has no valid pick under
the §5 rule (every QSS-top setup had an unreliable label): no pick, N_bar not reached, its contrast uses 4 repeats.
A final setup that is unreliable in S5 counts as a loss for its repeat in the 3-of-5 tally.
(7) A3 closed (27 Nov, Ibrahim), AFTER seeing the S5 results: the headline metric changes post hoc from the
pre-registered mean of 7 clean stochastic laps to the FASTEST LAP (deterministic flying and clean stochastic, over
seeds 900-909). Under the pre-registered metric A3 fails the 0.40 s bar (RL +0.23 s vs lookup02; matches CMA-ES).
Under fastest lap: RL 83.40 det / 85.80 stoch (best of 5), per-repeat mean 83.86 / 86.00; TuRBO 83.92 / 85.99;
CMA-ES 84.16 / 86.17; lookup02 84.23 / 86.35. RL ties TuRBO, beats CMA-ES, 0.55-0.83 s vs lookup02. Both results
are reported. Known weakness kept open: the zero-driven guess Z_RL (87.37 s, unreliable). Next: OCD generalisation
test, held-out track Monza.
(3) A3 is a testing/finalization stage before the major training. Results go to docs/results; no thesis text.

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
Throughput assumption: about 80 jobs/h at K* = 10k and about 50 jobs/h at K* = 20k, 8 processes, fixed K*, no
selection episode. S1 measures the real figure; all hours below scale with it. Re-scoring a stored snapshot
(7-in-30 + det) takes about 1.5 process-min. Job counts are upper bounds before the (setup, seed) cache; the expected
count after de-duplication is given where it differs.

| step | content | jobs | Mac wall-hours, 10k / 20k | acceptance |
|---|---|---|---|---|
| S0 | consolidation (§8); do it first so S3–S4 code lands on one branch | 1 | ≈ 0.2 / 0.2 | tests green; one A2 hold-out job is bit-identical on the new branch; no path hack |
| S1 | R6b measurement protocol (must-fix 1) | as §3 | ≈ 1.0 / 1.0 | D-1..D-3 done; K* rule applied; Ibrahim confirms K* (Q1); gate σ_seed(native) ≤ 0.30 s, native clean rate ≥ 0.85 |
| S2 | sanity check of the best setups (must-fix 2) | 9 | ≈ 0.4 / 0.4 | knob/bound table, QSS and driven attribution; §11 #4 items reported (Q6) |
| S3 | baselines + A3 QSS batch + smoke (must-fix 3) | 8 + 4 × 8 + 8 = 48 | ≈ 1.0 / 1.2 (incl. test runs) | unit tests (budget accounting, seeds, shared batch 1, determinism given seed, hand-over rule H(n), reach rule); smoke B = 16 for the 4 driven methods, QSS-CMA with its 8 jobs |
| S4a | critic replay test (offline) | 0 | ≈ 0.2 CPU | aggregator fixed by the pre-registered rule |
| S4 | 5 hands-off repeats: shared batch 1, 4 driven methods × 40, QSS-CMA 8 | 5 × (8 + 4 × 40 + 8) = 880 | ≈ 11.0 / 17.6 | manifest (incl. §7 rules and the provisional bars) hashed and committed before launch; 0 human steps; 20 driven runs + 5 QSS-CMA runs complete |
| S5-final | pre-registered final evaluation, seeds 900–909 | ≤ 38 × 10 = 380 (≈ 340 expected) | ≈ 4.8 / 7.6 | every listed setup on all 10 seeds; analysis exactly as §7 |
| S5-curve | fresh-seed re-tests of the hand-over setups H(n), seeds 900–903 | ≤ 85 × 4 = 340 (≈ 220 expected) | ≈ 4.3 / 6.8 | every H(n) of every run has 4 fresh labels (or 10 if it is an S5-final setup) |
| total | | ≤ 1,660 driven jobs after S1 | **≈ 23 h upper, ≈ 21 h expected (10k); ≈ 35 h upper, ≈ 32 h expected (20k)** | |

How the total moved from §0 (≈ 12 h at 10k, 3 repeats): +4.4 h for repeats 4–5 in S4, +2.0 h for the larger S5-final
list (5 repeats, zero-driven guesses, lookup01), +2.8 to +4.3 h for the curve re-tests (§7.2).
S4 and S5 run unattended. The hours are Mac compute for the experiment; they do not touch the inference cost of the
setup agent (Ibrahim's 25 Nov clarification).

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
Common rules for every driven method [J unless marked]:
- **Methods (§0, Q4).** Four driven search methods: RL setup agent, CMA-ES, TuRBO-1, local random search. Plus
  QSS-CMA (QSS search, 8 driven confirmation jobs). The game-lookup baseline is batch 1 itself (§7: curve point n = 8).
  The global random floor and the separate game-lookup run are dropped [F, §0].
- **Repeats.** 5 per method, repeat index r ∈ {0, ..., 4} [F, §0]. All 5 repeats run on one scheduler (§6).
- **Budget.** B = 48 driven evaluations = 6 batches of 8, where one evaluation = one (setup, fine-tune seed) at K*.
  - Batch 1 is the same for all methods: the top-8 feasible real game setups on the Barcelona layouts by C3 critic q1
    (median style, uniform ĝ), the A2 round-1 lookup rule. If it reproduces the A2 list, these are lookup01–08, so
    lookup02 (the bar reference) is in batch 1. S3 checks this. Batch 1 is run once per repeat and shared.
  - Batches 2–5 (32 evaluations) belong to the method.
  - Batch 6 is confirmation: the method's top-4 reliable setups by mean label get 2 more seeds each (CMA-ES: top-3 plus
    `xfavorite`, below). The final pick is the best mean label among the batch-6 setups.
- **Seeds.** Repeat r, evaluation index j ∈ {0, ..., 47} uses fine-tune seed 1000 + 100 r + j for every method (common
  random numbers by index; seeds 1000–1447). Optimiser RNG seed = r + 1 for every method (pycma treats 0 as "clock").
  Seeds 900–909 are never used in search; they are reserved for S5.
- **Incumbent / hand-over rule H(n).** After n evaluations, H(n) = the reliable setup with the lowest mean in-search
  label among setups driven so far (ties: earlier). It is the RL ball centre and the local random search centre, and
  it is the hand-over setup read in §7 for every method. H(48) = the final pick.
- **Start and step size.** The start is the best batch-1 setup, H(8). The initial typical step is about 0.35 in
  normalised 15-D norm for every local method: RL r0 0.35; CMA σ0 0.09 per knob (expected norm 0.09·√15 ≈ 0.35);
  local random σ 0.09 per knob; TuRBO L0 0.32 box side in [−1, 1] units (uniform per-coordinate sd 0.32/√12 ≈ 0.09).
  Why: A2 moves of norm 0.3–0.45 changed driven laps by −1.1 to +0.75 s, well above the 0.20 s noise [C, §0].
- **Feasibility.** As A2 (K_b ≥ 0, translator and lift warnings). An infeasible point is bisected toward the method's
  incumbent. Repairs and duplicates (< 0.02 from an evaluated point) cost nothing and are re-proposed.
- **Unreliable labels** (< 7 clean in 30) get no number, per A2 decision 0.1. CMA-ES ranks them last (it is
  rank-based, so a finite placeholder that only fixes the order is used; it is never reported or regressed). GP and
  critic regressions exclude them. They count against the budget.
- **Noise level.** σ_seed = σ_seed(R6b native) from S1 D-3. It is the same number in the RL ball rule, the TuRBO
  success rule and the GP noise.
- **QSS** laps are free (not budget) and open to the methods designed to use them: RL and QSS-CMA. CMA-ES, TuRBO-1
  and local random search are black-box and do not use QSS or the game critic beyond the shared batch 1. The report
  says so.

| method | definition |
|---|---|
| CMA-ES, driven | pycma, pinned version (4.6.0 per the research note). popsize 8 (default for n = 15 is 12; deviation stated: one generation = one batch of 8) [L, research §1.1]. σ0 0.09 per knob, default `CMA_stds` (none). x0 = H(8); batch 1 is not told to CMA-ES as a generation [L, research §1.6]. Bounds [−1, 1], default `BoundTransform`; the driven point is the returned phenotype [L, §1.3]. No noise handler [L, §1.4]. `CMA_elitist` False, `CMA_active` default [L, §1.5]. Exactly 4 ask/tell cycles = batches 2–5, `maxfevals` 32, `es.stop()` ignored, `tolflatfitness` raised so placeholder ties cannot stop it [L, §1.7]. seed = r + 1. Batch 6 = top-3 reliable by label (2 seeds each) + `es.result.xfavorite` (2 seeds); if `xfavorite` is a duplicate of an evaluated point, the 4th-best label takes its place [L, §1.5]. Final pick = best mean label among these 4. Expected behaviour at this budget: close to local random search with a moving mean (C stays ≈ 94 % identity) [L, research §1.0, §2.1]. |
| TuRBO-1, driven | Trust-region BO after Eriksson et al. 2019, numpy/scipy (extend `critic2.GP` with predictive variance and joint sampling). GP: ARD Matérn-5/2 (TuRBO default, to verify, §11), constant mean, y standardised per refit, **noise variance fixed at σ_seed²** (scaled), lengthscales bounded and fitted by L-BFGS-B with 5 restarts. Initial design = the 8 shared batch-1 labels (replaces TuRBO's Latin-hypercube start; deviation stated). Region: centred on the evaluated reliable point with the best posterior mean; side L·λ_i / (Π λ_j)^(1/15), clipped to [−1, 1]; L0 0.32 (TuRBO's default start is wider; deviation E6), L_max 2 (box width), L_min 0.04 (all [−1, 1] units). A batch is a success if its best reliable label beats the centre's posterior mean by more than σ_seed, else a failure. L ×2 after 3 consecutive successes, ×0.5 after 2 consecutive failures (τ_fail = ⌈max(4/q, d/q)⌉ = 2 for q = 8, d = 15; to verify). Restart below L_min (unreachable in 4 batches from 0.32: shown, not used). Batch of 8 by Thompson sampling: 8 joint posterior draws on 4,096 Sobol points in the region, argmin of each, de-duplicated. Batches 2–5 = 4 TuRBO batches; batch 6 = common confirmation rule. |
| local random search | 8 Gaussian perturbations (σ 0.09 per knob) of the current H(n) per batch, seed r + 1. The A2 "pert" arm, the best arm in A2 [C]. |
| QSS-CMA → driven | QSS-CMA-ES (popsize 16, σ0 0.09, 150 generations, seed r + 1) from H(8), free. Its top-4 distinct QSS points (dedupe at 0.1) get 2 driven seeds each (evaluation indices 8–15, so 8 jobs per repeat and 16 driven evaluations used in total with batch 1). Final pick = best mean of 2 labels among the 4. |
| RL setup agent | §6. |

Search cost: 5 × (8 + 4 × 40 + 8) = 880 jobs.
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
z-scored game q1. Ensemble of M = 5. Each member uses its own init seed (derived from r) and its own bootstrap of the
driven rows; QSS rows are shared (A2 B8; Pearce et al.). With no driven rows the residual output is fixed at 0, so the
driven prediction equals the QSS head.
Interface (C3 §0c): `forward(state, action) -> (q1, q2)` = members 0 and 1, `Q1(state, action)`, plus
`members(state, action) -> (5,)`. The state is constant here (Barcelona, median style, uniform ĝ).

**Pessimism** [L via `critic_for_td3_actor.md`]:
1. Selection score LCB = mean − 1.0·std over the 5 members (on q = −lap). EDAC Eq. 3 puts the min of 5 at about
   mean − 1.19 σ; twin-min is only about 0.6 σ. Coste et al. 2023: pessimistic ensembles cut over-optimisation.
2. Hard trust ball around H(n), r0 0.35, ×1.5 if the batch's best reliable label beats H(n)'s label by more than
   σ_seed, else ×0.5, kept in [0.1, 0.7] (TuRBO, Eriksson et al.; A2 B12).
3. Refit after every batch (Gao et al. §4.3; Fannjiang & Listgarten).

COMs is not the default. It adds τ and inner-ascent settings, and ~50 driven rows cannot tune them (COMs Eq. 4 was
tuned on large offline sets). It is only an arm in S4a. [J]

**Actor** (TD3 alignment kept).
- A1 encoder frozen, residual head as in `scripts/a2_local_actor.py` (output = anchor + bounded delta).
- It is trained on **Q1 of this critic**, not on the local ridge model used in A2. The A2 actor did not follow Q1,
  which broke §0c.
- Loss = −λ·Q1 + BC to anchors (top 25 % reliable, at least 3), A1 D4 λ calibration, α = 1.
- Then projection into the trust ball and feasibility repair. One output per anchor, dedupe at 0.1.

**Zero-driven guess Z_RL (new, §0; computed once before S4, no driven job in search).**
- Game critic (q1 feature) + A1 + QSS only: the critic above fitted on the A3 QSS batch with zero driven rows
  (residual = 0); one anchor, `a1_median` (the A1 Barcelona proposal used in A2), with the A1 encoder that produced it.
- Actor trained on that Q1 with BC to the anchor, exactly as in a search batch; then **one forward pass** at the
  anchor, projection into the r0 = 0.35 ball around `a1_median`, feasibility repair.
- Fixed seeds (ensemble seeds of r = 0), so Z_RL is one setup for all repeats. It is hashed into the S4 manifest and
  driven only in S5 (10 seeds). It is not added to batch 1, which stays shared (Q5).
- Comparators, also built before S4 and driven only in S5: `lookup01` (game critic alone: q1 rank 1), `a1_median`
  (game critic + A1), and Z_QSS = QSS-CMA (§5 settings, seed 1) from `a1_median` with no driven data (QSS alone from
  the same anchor). Together they split Z_RL into the A1 step and the QSS step.

**Per batch (2–5), fully automatic.**
1. Add QSS sweeps ±0.1 around the run's top-3.
2. Refit the ensemble.
3. Update the actor.
4. Candidates = actor outputs + 256 perturbations of H(n) inside the ball.
5. Rank by LCB. Take up to 4 actor outputs, then fill to 8 by LCB. The actor's output at the H(n) anchor is always
   in the batch.

Batch 6 = the common confirmation rule (§5). The production output (one actor forward pass at the end) is logged and
goes into S5.
Logs per candidate: Q1 claim, ensemble mean/std, LCB, distance to the nearest measured setup, projection flag.
Claimed vs measured is reported per batch and decides nothing. The actor's forward-pass output after every batch is
logged (not driven) so the thesis can show how the one-pass guess moves with n.

**Hands-off run.**
- One command runs all 5 repeats and all methods, batch by batch, on one 8-process scheduler. Repeats are
  interleaved so every scheduler round is full. Each method's state is saved after every batch so the run can resume.
- Results are cached by (setup, seed) hash. That is exact because jobs are bit-identical (A2 A4/B18). Shared batch 1
  and CRN duplicates are therefore driven once.
- A crashed job is retried once with the same seed; if it fails again it counts as unreliable.
- No stop rule (fixed budget). No human step until S5. After S4 the S5 lists (§7.1, §7.2) are generated
  mechanically from the run logs and hashed before any S5 job runs.

## 7. S5: pre-registered final evaluation and analysis (must-fix 5)
Every rule below, the bars (Q2 0.40 s, Q3 δ 0.15 s, provisional) and the seed lists are hashed into the S4 manifest
before any S4 job runs. The S5 setup lists are generated from the S4 logs by these rules and hashed before S5 runs.

**Headline [F, §0].** (1) Each method's hand-over setup H(n) against driven evaluations used, n ∈ {0, 8, 16, 24,
32, 40, 48}, measured on fresh seeds. (2) N_bar: the number of driven evaluations each method needs to reach the
"noticeable" bar. (3) The RL zero-driven guess Z_RL. Why: the setup agent's inference must be cheap; a method that
needs hundreds of driven setups to decide is not usable.
**Single-track caveat.** On Barcelona the RL agent still learns from driven setups. One-forward-pass deployment on new
tracks is the later generalisation stage; Z_RL is the only A3 number that speaks to it.

### 7.1 S5-final: setups on seeds 900–909 (≤ 38 setups, ≤ 380 jobs)
- final pick H(48) of every driven run: 4 methods × 5 repeats (20);
- QSS-CMA final pick per repeat (5);
- RL production output per repeat, if different from the pick (≤ 5);
- zero-driven setups: Z_RL, Z_QSS, `a1_median` (3);
- references: R6b native control at K*, `lookup01`, `lookup02` (bar reference), pert4, the A2 residual actor (5).
Label as S1: K*, 7-clean-in-30 stochastic mean. All paired by seed. Det laps reported only.

### 7.2 S5-curve: fresh re-tests of the hand-over setups (≤ 85 setups, ≤ 340 jobs, ≈ 220 expected)
**Problem.** The in-search label of H(n) is the minimum over many single-seed labels, so it is optimistic (winner's
curse). The bias grows with n and depends on the method: a method that drives many near-equal points collects more
of it. A2 measured it: the top-3 lost 0.25, 0.16, 0.28 s (round 2) and 0.08, 0.05, 0.24 s (round 3) on confirmation
[C, `a2_round2.md`]. For 8 equal setups the best label is about 1.4 sd ≈ 0.28 s optimistic [L, research note §1.6,
its arithmetic]. That is the same order as the 0.40 s bar. In-search curves and an in-search N_bar would be biased
toward noise-chasing methods. [J]
**Design.** Re-test every H(m, r, n), n ∈ {8, 16, 24, 32, 40}, on the 4 fresh seeds 900–903, chosen by the fixed rule
H(n) (§5) that uses only in-search information. A fresh label of a setup chosen without it is unbiased for that
setup's true label, for every method alike. H(48) and the n = 0 setups are S5-final setups and already have 900–909.
- Count: H(8) is the shared batch-1 best, ≤ 5 distinct; n = 16..40: 4 methods × 5 repeats × 4 = 80. Setups within
  0.02 of an S5-final setup or of each other are one setup (cache); `lookup01`/`lookup02` as H(8) cost nothing.
  Upper bound 85 × 4 = 340 jobs (4.3 h at 10k, 6.8 h at 20k); expected about 220 jobs (2.8 h / 4.4 h), because
  H(n) often does not change between budgets and H(40) is often the final pick.
- Seeds 900–903 are the first four S5 seeds, so every curve point is paired by seed with `lookup02` and native.
- Why 4 seeds: it is the smallest number at which a paired mean of 0.40 s also clears the lower-bound condition of
  the bar (t₃ = 3.18) whenever the paired seed sd is ≤ 0.25 s; R6b paired sds for nearby setups are 0.15–0.20 s
  [C, R6b hold-out deltas]. With 3 seeds (t₂ = 4.30) it needs sd ≤ 0.16 s, so true 0.40 s gains would fail the rule. [J]
Rejected [J]: (a) a model-based correction from in-search data (shrinkage, GP or critic posterior): the model is
method-dependent (TuRBO's GP, RL's critic) and would itself rank methods; (b) re-testing at fewer budgets: loses the
8-evaluation resolution Ibrahim asked for and saves only about 1.5–2 h; (c) a statistic from the final picks only: it
cannot give intermediate points. Fallback if hours must be cut: a back-off scan (re-test from n = 40 down, stop at the
first failure of §7.4) gives exactly the same N_bar for fewer jobs, but leaves curve points empty.

### 7.3 Curves
- Gap g(m, r, n) = mean over seeds s of [label(`lookup02`, s) − label(H(m, r, n), s)], in s and %, > 0 = faster than
  `lookup02`. Seeds = all fresh seeds of H (900–903, or 900–909 for S5-final setups) where both are labelled.
  The same against R6b native is shown.
- Plot per method: x = driven evaluations used (batch-6 re-seeds count: n 41–48 add no new setup); every run as a
  thin line, the median and the mean over the 5 repeats, the bar at 0.40 s. Markers at n = 0: `lookup01`,
  `a1_median`, Z_QSS, Z_RL. Z_RL is not joined to the RL line at n = 8, because H(8) is the shared batch-1 best (Q5).
  QSS-CMA is plotted at n = 8 and 16 (its whole driven use).
- Second panel: the in-search curve (label of H(n) in search) and the measured winner's curse, in-search minus
  fresh, per method and n. Free; it shows the size of the bias the design removes.

### 7.4 "Reached the bar" rule (exact)
For run (m, r) and budget n, B(m, r, n) is true iff, on the fresh seeds of H(m, r, n):
1. reliable: all 4 seeds labelled (4-seed setups), or at most 1 of 10 unlabelled (S5-final setups);
2. mean g ≥ the Q2 bar (0.40 s provisional; the value in the hashed manifest);
3. the lower end of the two-sided 95 % paired-t interval of g is > 0 (df = labelled pairs − 1).

N_bar(m, r) = the smallest n ∈ G_m with B(m, r, n′) true for **every** n′ ∈ G_m, n′ ≥ n ("reached and stays
reached"). G_m = {8, 16, 24, 32, 40, 48}; QSS-CMA G = {8, 16}. If B is false at the last point of G_m, N_bar =
"not reached" (> 48; QSS-CMA > 16). The "stays" part blocks a lucky 4-seed pass followed by a worse hand-over and
anchors every success on the 10-seed final pick.
Zero-driven: Z passes iff B is true on its 10 seeds. RL's driven setups needed: N*_RL(r) = 0 if Z_RL passes, else
N_bar(RL, r). Z_RL is one setup, so the 0 applies to all 5 repeats or to none.
Per method: the 5 values; the share of repeats reached by each n (a step curve; the runtime-to-target ECDF used in
COCO, §11); the median ("> 48" if fewer than 3 of 5 reach); ERT = (evaluations used by all runs until reaching, 48 for
runs that never reach) / (number of runs that reach).
Comparison (Ibrahim to confirm, §0b): "RL needs fewer driven setups than X" only if N*_RL(r) < N_bar(X, r) in at
least 4 of 5 repeats (paired by shared batch 1 and seeds) and higher in none; two "not reached" are a tie. The
one-sided sign-test p is shown (5 of 5: 0.03); the word "significant" is not used.

### 7.5 Final-budget gates (n = 48, seeds 900–909)
- Per setup: mean over labelled seeds, clean rate, number of unlabelled seeds. Two or more unlabelled of 10 =
  "unreliable": the setup cannot meet the bar.
- Repeat-level contrasts: d_r(X) = mean over seeds of [label(X's pick in repeat r) − label(RL pick in repeat r)],
  paired by seed and by repeat. Interval = one-sample t over the 5 values (df 4), which carries seed and
  between-repeat noise. Per-repeat paired-t intervals (df 9) are shown alongside. The two-level bootstrap is a
  sensitivity check only (Colas et al. 2019 §6 warn against the bootstrap at small N [L, research note §3]).
- **Success** = both of:
  - (a) RL non-inferior to CMA-ES driven: one-sided 95 % lower bound of mean d_r(CMA-ES) > −0.15 s (Q3);
  - (b) the Q2 bar, pooled: mean over repeats of g_r = label(`lookup02`) − label(RL pick r) ≥ 0.40 s with the lower end
    of the two-sided 95 % t interval > 0, and g_r ≥ 0.40 s in at least 3 of 5 repeats (the 2-of-3 rule extended as
    a majority). An unreliable RL pick fails its repeat.
- Power, honestly: at a between-repeat sd of 0.20 s, (a) needs RL to be about 0.04 s faster than CMA-ES on average
  (bound = mean − 0.95 sd); (b) passes at a 0.40 s mean only if the sd of g_r is < 0.32 s.
- Reported, not gated: the same contrasts vs TuRBO-1, local random search, QSS-CMA, native and pert4; RL production
  output vs RL final pick; the zero-driven table (`lookup01`, `a1_median`, Z_QSS, Z_RL vs `lookup02` and native).

**Why 10 final seeds.**
- Label seed noise ≈ 0.20 s (R5, 30 dof). R6b paired differences for nearby setups have sd ≈ 0.15–0.20 s (hold-out
  deltas); the independent worst case is √2 × 0.2 = 0.28 s.
- At n = 10 the 95 % half-width is 0.12–0.20 s. That resolves the 0.40 s bar and roughly the 0.15 s margin.
- Between-repeat variance, not seeds, limits the method comparison; 5 repeats is still a small sample and is stated
  (Colas et al. 2019: show every run when N < 10 [L, research note §3]).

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
| E1 | Fixed K* for all setups; no det-based snapshot selection (Q1, decided) | 20k det completion 9/40 vs 31/40 at 10k, failing at one point (1,060 m) that stochastic laps rarely hit (2/325). Selection mixes K across setups (pert4 hold-out) [C]. A2 A5 already warned that selection is optimistic. | keep "faster of 10k/20k" (setup-dependent K, a confound); label both and take the min (selection bias) |
| E2 | Det episode reported only | Ibrahim's decision 3 [F]. Det fails on a knife edge. | det as tie-break or gate |
| E3 | R6b native control at K* in S1 and on all S5 seeds | Not measured so far [C]. Needed for σ_seed(R6b) and the native contrast. | frozen native as control (A2 B4: never the frozen driver) |
| E4 | S2 reports, never changes bounds | Q6 [F]. Ride height and camber are placeholder-driven [C]. | clamp ride height or camber now |
| E5 | B = 48, 6 × 8, batch 6 = confirmation; CMA-ES confirms top-3 + `xfavorite` | 8 processes; a batch takes one round of the scheduler. Confirmation reduces winner's curse (A2: −0.05 to −0.28 s on confirmation) [C]. pycma: `xbest` unreliable under noise, `xfavorite` is the best estimate [L, research §1.5]. | best single label as final (optimistic by about 1.9 σ, A2 B15) |
| E6 | Shared batch 1 = top-8 game lookups; same step scale (≈ 0.35 norm) for all local methods | Same information and same locality at the start (Q5) [F][J]. The step scale follows A2 move data [C]. | cold start from native; TuRBO's default L_init (too wide for this landscape [J]); σ0 0.2–0.3 (research §1.2 read 0.09 as a step norm, §0) |
| E7 | CRN seeds by evaluation index; optimiser seed r + 1; final seeds disjoint | Removes seed luck between methods at equal index [J]; pycma seed 0 = clock [L, research §1.7]. | independent random seeds; seed = r |
| E8 | Unreliable = no number; rank last or exclude | A2 decision 0.1 [F]. | a penalty value (contradicts 0.1) |
| E9 | Local random search is the "random" baseline; no global random floor | §0 [F]. In A2, perturbations beat the actor; random global setups mostly fail the 7-in-30 rule [C]. | global random floor (dropped by Ibrahim) |
| E10 | TuRBO-1 in numpy/scipy, GP noise fixed at σ_seed², shared batch 1 as initial design | §0 [F]: CMA-ES alone is a weak bar at 48 evaluations; TuRBO was the best default package in the BBO challenge with batches of 8 (Turner et al. 2021 Table 4); BO beats CMA-ES at small budgets (Santoni et al. 2024) [L, research §2]. 8–40 points cannot learn the noise level; S1 measures it [J]. | BoTorch (heavy dependency); global GP-EI (A2 GP CV R² 0.49–0.71 [C]); learned GP noise |
| E11 | Critic = 5-member bootstrap ensemble, TD3 interface kept; pessimism = LCB k = 1 at selection + trust ball | Round-3 twin 0 ranked new setups at −0.14 [C]. EDAC Eq. 3, Coste et al., Design-Bench Table 2 [L]. | twin-min only (≈ 0.6 σ, mild); COMs default (untunable on ~50 rows) |
| E12 | Actor ascends Q1 of the A3 critic (not the local ridge) | C3 §0c, Q9 [F]. A2's actor followed a ridge model. | LCB ascent (Q9: no switch in A3) |
| E13 | A3 QSS batch built again with no driven information | The A2 batch was shaped by R5-driven winners [C], which favours RL. | reuse the A2 batch |
| E14 | 10 final seeds; repeat-level t (df 4) for the gates; bootstrap as sensitivity | §7.5 [C][J]; Colas et al. 2019 §6 [L]. | 3–5 seeds (half-width > 0.3 s); two-level bootstrap as primary (5 clusters) |
| E15 | Consolidate by path checkout, not merge | 44 conflicts; actor-a1 has older driving code [C]. | full merge |
| E16 | 5 repeats per method | §0 [F]. Colas et al. 2019 Table 2: at N = 3 a Welch test has power 0.37 even at 2 sd [L, research §3]. | 3 repeats (§0 v1 plan) |
| E17 | Curves and N_bar from fresh re-tests (seeds 900–903) of a uniform hand-over rule H(n) | Winner's curse ≈ 0.2–0.3 s, method-dependent [C][L]; a fresh label is the only correction that is unbiased for every method [J]. | in-search labels; model-based correction; fewer budget points |
| E18 | "Reached and stays reached", 4-seed points, 10-seed anchor at n = 48 | Blocks multiple-look false passes; m = 4 is the smallest m where the bar's lower-bound condition is not binding at sd ≤ 0.25 s [J]. | first passage on in-search labels; 2–3 re-test seeds |
| E19 | Z_RL = game critic + A1 + QSS, one forward pass from `a1_median`; comparators `lookup01`, `a1_median`, Z_QSS | §0 [F]. The comparators split Z_RL into its A1 and QSS parts for 30 jobs [J]. | Z_RL in batch 1 (breaks the shared start, Q5) |

## 10. Risks to watch
| risk | metric |
|---|---|
| the gain is placeholder physics | share of final picks at the ride-height bound; S2 ablation (a)/(b) share of the gain; Z_QSS vs Z_RL |
| the gain is an adaptation gap, not a setup effect | D-2: lookup02 − pert4 gap vs K; label(K*) − label(frozen) vs distance to native |
| per-setup QSS shaping biases the fine-tune | Spearman of (driven − QSS) vs max \|v_qss − v_qss,native\| |
| fine-tune drift or collapse | det completion and stochastic clean rate per snapshot; mean-action drift |
| critic exploitation | claimed − measured per batch; ensemble std at picks; projection rate |
| winner's curse | in-search minus fresh label of H(n), per method and n (§7.3 second panel); single label minus 3-seed mean of the top-4 |
| N_bar set by threshold noise | share of curve points with \|g − 0.40\| < 0.10 s; N_bar with the 10-seed rule only at n = 48 vs the full rule |
| R6b noise larger than R5 | σ_seed(native, D-3); gate 0.30 s; paired sd on seeds 900–903 (> 0.25 s makes the 4-seed rule bind) |
| method ranking set by one lucky repeat | per-repeat contrasts; the 3-of-5 rule; per-repeat N_bar |
| fragile winners | clean rate over the 10 final seeds; unlabelled seeds; 4-seed unreliable count |
| throughput below 80 jobs/h | S1 measured jobs/h; S4 progress log (hours scale linearly) |

## 11. Needs web-researcher
1. TuRBO-1 (Eriksson et al., NeurIPS 2019): defaults for L_init, L_min, L_max, τ_succ, τ_fail(q, d), kernel
   (Matérn-5/2?), lengthscale and noise bounds, ARD scaling of the region, Thompson-sampling candidate set, restart
   rule. Which of them the A3 row changes.
2. COCO (Hansen et al., "COCO: a platform for comparing continuous optimizers in a black-box setting"): the exact
   definitions of the runtime-to-target ECDF and ERT with censored runs, to cite §7.4 correctly.
3. (Answered by `docs/research/A3_cmaes_small_budget.md`: pycma defaults, bounds, noise handling, elitism,
   CMA-ES vs BO at small budgets, repeat count.)

## 12. OPEN items this stage touches (not decided here)
§11 #1 (15 knobs, Q7), #4 (OCD fidelity, Q6), #8 (K*, λ, B laps = 7-in-30, Q1/Q8), #5 (no OCP baseline in A3;
stays open), #6 (brake torque 15 kN m for sf70h_f1 is in use; brake bias is a knob). §12: nothing reintroduced. The
C3 style input is constant (median) in A3.

## Changes from v1
- §0 kept verbatim; new §0b with two open points for Ibrahim (TuRBO gate, claim rule for "fewer driven setups").
- §2: steps re-costed for 5 repeats, 4 driven methods + QSS-CMA, S5 split into S5-final (≤ 380 jobs) and S5-curve
  (≤ 340 jobs). Totals ≈ 23 h upper / 21 h expected at 10k, ≈ 35 h / 32 h at 20k (v1: 16 h / 23 h; §0: 12 h).
- §5: method list per §0 (RL, CMA-ES, TuRBO-1, local random; QSS-CMA with 8 driven jobs). Game-lookup run and global
  random floor removed. CMA-ES row per the research note (seed r + 1, popsize 8, σ0 0.09, BoundTransform, no noise
  handler, no elitism, 4 cycles, `xfavorite` in batch 6). TuRBO-1 row fully specified (GP noise fixed at σ_seed²).
  Hand-over rule H(n) defined once for all methods.
- §6: zero-driven guess Z_RL and its comparators; 5 repeats on one interleaved scheduler; S5 lists generated and
  hashed after S4; actor output logged after every batch.
- §7: headline = fresh-seed curves of H(n) and N_bar; S5-curve re-test design (seeds 900–903); exact reach rule
  ("reached and stays reached"); repeat-level t (df 4) replaces the two-level bootstrap as primary; success rule
  extended to 3 of 5 repeats; power stated.
- §9–§11: decisions E5, E6, E7, E9, E10, E14 updated; E16–E19 added; risks and web-research list updated.
- Unchanged: header questions, §1, §3 (S1), §4 (S2), §8 (S0/S6), §12.

## A3-fix: RL arm after the actor diagnosis (30 Nov 2026; Ibrahim approved A-D; TuRBO and CMA-ES arms unchanged)
Why: `docs/results/A3_actor_diagnosis.md` (S4b/S5 data, main checkout): r fell to its floor in 4 of 5 repeats (the test compared the best of 8 noisy labels with H's
label, a minimum of noisy labels: 4/20 successes), the actor added 0.000 s over LCB-ranked ball points, and the ball did not travel (mean distance to start 0.39, TuRBO 0.86).
Every new `RLConfig` field defaults to the S4b behaviour: method `rl` reproduces S4b (identical evals and production output on the synthetic run, old vs new code). New methods
`rlfix` (actor slots) and `rlfix_noactor` = `rl.variant_config` presets; every proposal still lies in [-1, 1] and is snapped by `setup_map` as before. Labels: [M] measured, [J] judgement.
| | config field (S4b -> A3-fix) | rule |
|---|---|---|
| A | `radius_ref` h_label -> critic_mean; `r_bounds` (0.1, 0.7) -> (0.25, 1.0) | improved = best NEW label < ensemble-mean lap at H (control (1 + y / 100)) - sigma_seed; x1.5 / x0.5 as before. Floor 0.25 > `actor_dedupe` 0.1 (checked in `variant_config`). |
| B | `redrive_after` () -> (2, 4) | batches 3 and 5 start with H(16) / H(32) driven again (slot 0, seed of its index = fresh), no duplicate check; 30 new + 2 re-drive of the 32 method slots; H(n) and the hand-over use the mean of its labels. |
| C | `r0` 0.35 -> 0.5; `min_dist_driven` 0 -> 0.15; `knob_scale` None -> tiers; `actor_feasible_filter` False -> True | candidates and repaired proposals >= 0.15 from every driven setup (S4b: 0.02); infeasible actor outputs dropped, not bisected toward H. |
| D | `slot_fill` actor -> diverse; `diverse_pool` 64 | no actor is trained; the 4 actor slots hold greedy max-min points among the 64 best-scored feasible ball samples (same lcb_1 score, first = best); the other slots are the best-scored perturbations. Actor objective untouched (no LCB). |
Reference choice for A (critic mean, not the mean of H's labels) [M, offline replay of the 20 (RL repeat, batch 2-5) centres of S4b, refit as in `begin_batch`, vs the S5 fresh mean of H(n), 4 seeds]:
reference minus fresh: H's label -0.21 s (rmse 0.25), critic mean -0.09 (rmse 0.17); H's label plus one re-drive label -0.11 (rmse 0.15, simulated). Successes of the old test: label 4/20,
critic 9/20 (TuRBO's GP-mean test: 9/20), an oracle fresh-mean reference 18/20 (the best of 8 labels is itself ~0.27 s optimistic, so an unbiased reference makes the test almost always true;
the critic's remaining bias keeps it informative). The mean of labels is not denoised at batches 2 and 4 (H has one label until its re-drive in 3 / 5) [J]. The log keeps `improved_vs_h_label`, `h_mean_after_s` for a post-hoc comparison.
`knob_scale` [J, PLACEHOLDER, in-sample]: ball semi-axes by |z| of the pooled ridge fit on the 713 reliable S4b labels (bootstrap by setup, magnitudes only, no direction prior): |z| >= 2 (aero_level,
ride_height, roll share, brake bias, rake, aero front share, lsd drive, roll stiffness) 1.0; 1 <= |z| < 2 (camber rear, toe front, both ride freqs) 0.7; |z| < 1 or no OCD effect (camber front, toe rear,
lsd coast) 0.4; scaled to RMS 1 (1.20 / 0.84 / 0.48) so r keeps its meaning; ball = |(p - H) / scale| <= r. `r_down` stays 0.5 (the diagnosis suggested 0.8: Ibrahim to say).
Plan: `rlfix` and `rlfix_noactor`, repeats 0-4, same B = 48, batches, seeds (1000 + 100 r + j), shared batch 1 (cloned from a3_s4b, bit-identical), confirmation rule and S4b protocol, root `runs/a2_pilot/a3_fix`
(own manifest incl. both full configs). Compared with the stored S4b TuRBO / CMA-ES / RL results, then S5 on seeds 900-909 for the 10 picks (paired with the stored a3_s5 labels of lookup02, native, S4b picks):
the S5 runner needs a small extension for the new roots (not built yet). Post hoc: the fix was designed after S4b on the same seeds, so a gain over S4b `rl` is a development result, not a pre-registered one;
the 0.40 s bar and the success rules of §7.5 are not re-opened. Cost: 2 x 5 x 40 = 400 jobs at 110 jobs/h (S4 measured) = 3.6 h (5.0 h at 80/h); S5 picks 100 jobs = 0.9 h; total about 4.5 Mac-h
(about 6 h with curve re-tests of H(16..40), at most 160 more jobs).
Smoke (30 Nov, real OCD jobs, repeat 0, batches 1-3, both variants, `--smoke --smoke-batches 3`, root `runs/a2_pilot/a3_fix_smoke`): batch 1 cloned from a3_s4b, 31 new jobs, 0 crashed; the re-drive of H(16) ran in slot 0 of batch 3 on seed 1016 (one job shared by both variants, same setup);
all proposals >= 0.34 from driven setups and inside [-1, 1]; r went 0.5 -> 0.75 -> 1.0 in both (the new test is easy to pass when H(8) is a weak lookup: watch r_max in S4-fix).

## A3-confirm: pre-registered confirmatory run of the A3-fix arms (1 Dec 2026; Ibrahim approved; committed before any job runs)
Why: `knob_scale`, `r_down` 0.5 and the other A3-fix settings were fitted or chosen after S4b (seeds 1000-1447) and S5 (900-909); rlfix +0.46 s and TuRBO +0.29 s vs lookup02 there are development results. This run tests the frozen configs on seeds that played no part. [C] = checked in code or on disk, [J] = judgement.
1. Methods: `rlfix`, `rlfix_noactor`, `turbo`. CMA-ES is not rerun (it lost 5 of 5 repeats in S4b/S5: pace gain 0.03-0.16 s, mean 0.08 s). Local random search and QSS-CMA stay dropped.
2. Frozen exactly as in A3-fix: both `RLConfig`s (knob_scale tiers, r0 0.5, r_bounds (0.25, 1.0), r_down 0.5, radius_ref critic_mean, re-drive (2, 4), min_dist_driven 0.15, slot_fill), the TuRBO-1 config, driver R6b, K* = 10000, label rule, B = 48 (6 x 8, batch 6 = confirmation), shared batch 1 (top-8 game lookups), step sigma, prepare outputs (`a3_s4_prep`). `a3_search.py run --confirm` stops unless its `protocol.json` equals those of a3_fix and a3_s4b in every field except stage, methods and repeats. [C]
3. New repeats 5-9, root `runs/a2_pilot/a3_confirm`, 3 methods x 5 = 15 runs, `--procs 8`. What a repeat r uses [C]: fine-tune seed of evaluation j = 1000 + 100 r + j (repeats 5-9: 1500-1947; repeats 0-4: 1000-1447); optimiser RNG seed r + 1 (6-10; 0-4 used 1-5); critic-ensemble member seeds 10 r + m (50-94; 0-44); actor torch seeds 1000 r + 10 b + i, 1000 r + 99 (5020-9099; up to 4099). The start is not random: the same 8 game lookups, labelled again on the new seeds.
4. Disjointness [C]: the 713 labels that fitted `knob_scale` and every other S4b / A3-fix search label carry seeds 1000-1447. Listing every job directory under runs/ gives 271 distinct seeds, maximum 1447; below 1000 only 0-20, 800-802, 900-909. The fine-tune also seeds its 4 envs seed + 0..3, so a new seed must be 4 or more away from every used one (not just different): checked, no overlap for 1500-1947 or 920-929. The runners recheck this on disk before a launch (`search.used_job_seeds`).
5. Sharing: every job is a new (setup, seed) pair, so nothing is cloned from an earlier root; the three methods of one repeat share only the identical batch-1 jobs (same setup and seed = one job id).
6. S5 re-test, root `runs/a2_pilot/a3_s5confirm`: the 15 final picks plus the references `lookup02` and `native`, each on 10 fresh seeds 920-929 (not 910-919: those would share env seeds 910-912 with seed 909; 920-929 are disjoint from 900-909 and from every search seed, env seeds included). Same group, tag, job config and label rule as a3_s5. 170 jobs.
7. Primary endpoint: pace gain of a pick = mean over seeds in 920-929 labelled for both of label(lookup02, s) - label(pick, s) [s; > 0 = faster]; G(m) = mean over the five repeats of its picks' gains. A pick with 2 or more unlabelled seeds is flagged unreliable; its gain stays that of its labelled pairs (reported, not gated).
8. SUCCESS iff G(rlfix) >= 0.40 s AND G(rlfix) >= G(turbo) (repeats 5-9). Nothing else gates.
9. Secondary, reported not gated: fastest lap, deterministic and stochastic (per pick the fastest det flying lap and fastest clean stochastic lap over its 10 seeds; method mean over repeats; gain vs lookup02's on the same seeds); rlfix vs rlfix_noactor; pooled repeats 0-9 (0-4 from a3_s5fix and a3_s5 on 900-909, each repeat paired with lookup02 on its own seeds): per-method mean with t interval, Welch 95 % intervals rlfix - turbo and rlfix - rlfix_noactor, rlfix 5-9 vs 0-4.
10. No change after seeing results: no config, rule, metric, seed or repeat is changed or dropped. A crashed job is retried once, then unlabelled; an interrupted run resumes from its saved state, never with other seeds. `scripts/a3_confirm_compare.py` (committed before launch) writes `runs/a2_pilot/a3_s5confirm/comparison.txt`.
11. Power [J]: the five rlfix gains of repeats 0-4 have sd 0.29 s (se 0.13 s over five repeats): a true gain of 0.46 s passes 0.40 s with probability about 0.68, a true 0.30 s about 0.22. The rule is a point-estimate threshold as asked; the t interval is printed beside it.
Cost: 640 search jobs + 170 S5 jobs at about 125 jobs/h (A3-fix measured 124-128) = about 6.5 h (8 h at 100 jobs/h).
Implementation note (1 Dec, before any job; no rule changed): the guard of item 2 also ignores the `spec` label and the added `confirm` block, and compares `s4.rl_config` with a3_fix only (the a3_s4b RLConfig predates the A3-fix fields; their defaults reproduce it). Runners: `scripts/a3_search.py --confirm`, `scripts/a3_s5.py --confirm`, chain `runs/a2_pilot/a3_confirm_chain.sh`.
