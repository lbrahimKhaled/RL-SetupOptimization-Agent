# A2 round 2: architect review (23 Nov 2026)

Reviewed: `docs/specs/A2_round2_loop.md` (draft), against `docs/results/a2_pilot.md`, `docs/specs/A2_review.md`,
`rlsetup/a2/{job,tables,config}.py`, `runs/a2_pilot/jobs/*/result.json`, the A1 actor (actor worktree:
`docs/specs/A1_setup_actor.md`, `docs/results/actor_a1.md`) and the research notes `docs/research/critic_for_td3_actor.md`
§5 and `docs/research/td3_setup_actor.md` §6 (actor worktree). Section 0 of the spec is binding and is not reopened.
Labels: [F] formulation / §0, [C] code or a check run here, [L] literature (as cited in the research notes), [J] my judgement.

## Checks run for this review (read-only, nothing written except this file)
| check | result |
|---|---|
| QSS cost: `tables.compute_qss` + `tables.line_speed_profile` on the R5 setup, one process | **0.52 s + 0.04 s** (QSS lap 84.738 s, matches round 1). The spec's "~1 min per setup" is ~100x too high. |
| what a "stochastic lap" is (`job.py`: `sto_env = eval_env(..., 1, report_start)`, `lap_times_s[0]`) | lap 1 from the run-in at R5's start speed, stochastic policy. **Not a flying lap.** |
| stochastic clean mean minus J, clean5 jobs with >= 5 clean stochastic laps (n 26) | **+1.96 s** (sd 0.33 s) |
| seed sd of the stochastic clean mean (R5 x5, aero 0.40 x3, aero 0.60 x3; pooled, 8 dof) | **0.15 s** (det J: 0.28 s pooled, R5 alone 0.38 s) |
| within-job sd of clean stochastic laps (median, 42 jobs) | 0.22 s, so the 10-lap mean has SE ~0.07 s: the seed, not the lap count, dominates |
| jobs with any clean lap: det flying / stochastic / either | 31 / 49 / 49 of 53 |
| concurrency used in round 1 | caps 4 and 6 only; 8 was never run |

## Verdicts
| part | verdict |
|---|---|
| 1 driven label, pooling, re-scoring | CHANGES-REQUIRED (B1-B4) |
| 2 QSS batch | APPROVE-WITH-AMENDMENTS (B5-B6) |
| 3 two-head critic | APPROVE-WITH-AMENDMENTS (B7-B10) |
| 4 actor update | CHANGES-REQUIRED (B11-B14) |
| 5 loop and stop rule | CHANGES-REQUIRED (B15-B17) |
| 6 compute on 8 processes | APPROVE-WITH-AMENDMENTS (B18) |

## 1. Driven label

[C] Det flying laps (~85.2 s on R5) and stochastic one-lap runs (~87.4 s on R5) are different quantities: the
stochastic lap starts from the run-in and uses the sampled policy; it is ~2 s slower. Pooling raw laps, "det first",
makes a row's label depend on how many laps of each kind it happened to keep: lookup02 (det undrivable, 10/10
stochastic) would get a label ~2 s too slow. That is an artefact the actor would learn.

- **B1 (pooling rule) [C][J].** Never pool raw laps across kinds. Per job compute two gaps, each against the R5
  control of the **same kind**:
  - g_det = mean clean det flying laps of the kept checkpoint (partial runs: their completed laps, per §0.1) vs the R5
    control det mean;
  - g_sto = mean clean stochastic laps vs the R5 control stochastic mean.
  Control mean of a kind = mean over control **seeds** of each seed's clean mean (not over laps; laps would overweight
  the seeds that did not crash). Both in % of the control mean.
  y_drv = inverse-variance mix of the available gaps, w_k = 1 / sigma_k^2 with sigma_k the pooled seed sd of that kind
  from the replicated setups (now 0.28 s det, 0.15 s sto, so w_sto ~ 0.78 of the weight); if only one kind exists,
  use it; if none, missing (§0.1). "Det first" survives as the tie-break and as the headline number in the report;
  it cannot be the label rule, because det is the noisier kind and missing on 18 of 49 labelled jobs.
  Recompute sigma_k and the control means after every round; labels are a pure function of stored data, so all rows
  are re-labelled each round (log the label-rule version).
- **B2 (selection bias of "clean only") [C][J].** A clean-only mean is conditioned on not crashing; on a fragile
  setup the surviving laps are the benign ones, so its mean is biased fast and the critic will rank fragile
  setups too high. Round 1 has the direction (aero 0.40 seed 0: 6/10 clean, 88.36 s; seeds 1-2: 8 and 7/10,
  88.68 s), n too small to size it. Binding within §0.1: every row stores n_clean_det, n_clean_sto, clean rate; every
  table that shows y_drv shows the clean rate next to it; the report gives Spearman(clean rate, y_drv residual).
  A minimum clean count for a row to carry a driven label is a change to §0.1, so **Ibrahim decides** (Q1).
- **B3 (re-score round 1) [C].** Re-score all 53 jobs from `result.json` (no re-runs): g_det, g_sto, y_drv, counts.
  Replicates (controls, aero) stay as separate rows; CV folds group by setup digest (B9). r5_ft_repeat is a bit-identical
  duplicate of r5_ft seed 0: drop it from training and from sigma estimates.
- **B4 [C].** The control is the R5 setup fine-tuned (seeds >= 0), never the frozen R5.

## 2. QSS batch

- **B5 (cost and size) [C].** QSS is ~0.6 s per setup, so the batch is not a budget question. Use ~1,000 feasible
  setups (~10 min on one process). Composition, fixed by rule and hashed before round 2 (as A12): (a) one-knob sweeps
  around R5 at ±0.15, ±0.3 p for all 15 knobs (60); (b) the same sweeps around each of the round-1 top-5 clean setups
  by y_drv (300); (c) Gaussian perturbations, radius 0.1-0.6, around every round-1 clean setup (~300); (d) A1 actor
  outputs for all styles and seeds (as delivered); (e) the critic's top real Barcelona setups; (f) a space-filling
  sample of the round-E support box (~200, not more: random setups do not drive, and the critic only needs to be right
  where the actor will go). Infeasible draws are recorded and replaced (rejection counts logged).
- **B6 [J].** Every driven setup also gets its QSS row (already true). After each round, add QSS sweeps (b, c) around
  that round's top-3; cost is seconds.

## 3. Two-head critic

[C] Round 1: J - QSS grows with the distance to R5 (rho 0.69); near R5, QSS orders driven laps well (C4, rho 0.93);
pooled QSS vs J rho 0.08, QSS vs stochastic mean rho 0.66. So "driven = QSS + adaptation gap(p)" is the structure
in the data. [L] Few-label correction of a cheap model by a residual network: Meng & Karniadakis (arXiv:1903.00104);
"a few hundred labels can only correct a small head or residual": Gao et al. (arXiv:2210.10760) §3.3, both via the
research note §5.

- **B7 (head structure) [J].** Primary architecture: shared body 2 x 64 → ŷ_qss; ŷ_drv = ŷ_qss + g(body), g a
  1-layer head with its own (stronger) weight decay. This is still two heads on one body (§0.4). The spec's free
  two-output head is the comparison arm. Inputs: 15 knobs in [-1, 1] and q1(p) z-scored; the actor's gradient flows
  through q1 (otherwise the prior adds nothing to the actor). Loss = mean over QSS rows + w_drv x mean over driven
  rows (per-head means, not a sum over rows; else 1,000 QSS rows drown 50 driven ones); w_drv in {1, 3, 10} by CV.
- **B8 (twins) [L][J].** Two copies, each on its own bootstrap of the driven rows (QSS rows shared), so that twin
  disagreement means data uncertainty, not only init (anchored / bootstrapped ensembles, Pearce et al.
  arXiv:1810.05546, research note §5). Q1 = twin 0 stays the actor's score (A1 winner); the twin gap at every
  proposal is logged (B14).
- **B9 (CV and what to compare) [J].** Folds grouped by setup digest. Two schemes: 5-fold grouped CV and
  forward (train on rounds < k, predict round k; from round 3 on). Per head: R², Spearman, RMSE in s, all with
  bootstrap CI (n_drv ~ 40-80 means CI width ~±0.3 on Spearman: say so). Arms on the driven head:
  (i) residual (B7) vs free two-output; (ii) with vs without q1; (iii) with vs without the QSS head (driven-only MLP);
  (iv) baselines that must be beaten: constant, ridge on p, **ŷ_drv = a + b·QSS + c·distance-to-nearest-clean-measured-setup**
  (the round-1 structure in three numbers), and a GP with ARD on (p, QSS). If the MLP does not beat the 3-parameter
  baseline in grouped CV, the actor update uses the baseline-shaped residual instead (Ibrahim informed, no silent switch).
- **B10 [C].** QSS head: exact labels, so CV R² should be > 0.9; if it is not, the body is too small and the driven
  head comparisons are meaningless — fix that first.

## 4. Actor update

[C] The state is fixed in A2, so the "actor" is one output vector per seed: anchored gradient ascent on the critic
from 5 inits. Round 1: the 5 A1 seeds' median-style outputs are within ~0.1 of each other (distance to R5 2.89-2.93),
so "5 seeds x best output" is ~1 distinct proposal. [C] The A1 game top set at Barcelona drove no faster than R5
(median 85.75 s vs 85.15 s control) and 4/10 were undrivable; with min-over-set BC (A1 D3) unmeasured game setups pull
the actor toward a region OCD says is not better.

- **B11 (anchor set) [C][J].** Anchors = OCD-driven setups with a driven label, top 25 % by y_drv (at least 5),
  restricted to clean rate >= the Q1 floor. Game top-set members enter only if OCD-driven and passing the same rule.
  The game prior reaches the actor through the q1 input (B7) and the A1 initialisation, not through anchors.
- **B12 (trust region) [C][L][J].** Hard projection of every proposal into the ball of radius r (normalised knob
  space) around its nearest anchor, then the A1 D8 feasibility bisection. r_2 = 0.3 (the C4 radius: all 7 moves drove
  clean5 and QSS ordered them at rho 0.93). Per round, TuRBO-style (Eriksson et al. arXiv:1910.01739, research note
  §6): r x 1.5 if the round's confirmed best improved (B16), r x 0.5 if not; r in [0.15, 0.6].
- **B13 (λ and seeds) [J].** Keep D4 (score / detached std, times α) but compute the std over the anchor set and the
  trust-region region, not over all rows (the person/random rows at +6 to +12 % would make λ tiny near the top).
  α: largest of {0.5, 1, 2.5, 5} for which the median pre-projection distance to the nearest anchor is <= r (the A1
  rule "largest α that stays near the data", with r in place of D*). For diversity, run the update once **per anchor**
  (BC to that anchor only) with seeds 0-1, take the best output per anchor, dedupe at distance >= 0.1. That replaces
  "5 seeds x best".
- **B14 (exploitation monitor) [J].** Per proposal log: Q1_drv claim, twin gap, distance to nearest anchor,
  projection active. Per round report claimed vs measured gain of the proposals (A1 found a 15x overclaim on the game
  data). Keep the incumbent best as a standing candidate every round (PEX idea, research note §6).

## 5. Loop and stop rule

[C] Same setup + same seed is bit-identical (A4). So "2 R5 controls per round, shared seeds" re-buys data we already
have. [J] The round's best of ~20 single-seed labels is optimistic by about E[max of 20 normals] x sigma ≈ 1.9 x 0.15 s
≈ 0.28 s on the stochastic gap — the same size as any improvement we can hope to see; comparing two such maxima
(the spec's stop rule) stops or continues on noise.

- **B15 (seeds and controls) [C].** Every replicate uses a fresh seed; seeds 0-4 are used. R5 controls: 2 per round on
  new seeds (5-6, 7-8, 9-10). Proposals use seeds from the control pool of their round (unpaired comparison against the
  pooled control mean; the paired test stays a secondary view, round-1 A10).
- **B16 (confirm before claiming) [J].** Each round is two waves: wave 1 = proposals + controls; wave 2 = the top 3 of
  wave 1 by y_drv (clean rate >= floor) get 2 more fresh seeds each (6 jobs). Confirmed value = 3-seed mean.
  The incumbent is the best confirmed setup so far (round 1's top 3 are confirmed in round 2's wave 2 as well).
- **B17 (stop rule) [J].** Continue to the next round only if the new confirmed best beats the incumbent's confirmed
  mean by more than 2 x sigma_drv x sqrt(2/3) (~0.25 s with sigma 0.15 s; recompute sigma each round). Also stop and
  report if the forward CV Spearman of the driven head is <= 0 (the critic is not guiding; proposals are then no
  better than perturbations). Hard cap: rounds 2-4. Claims follow A16: "beats R5" only on confirmed 3-seed means,
  with clean rate shown.

## 6. Compute

- **B18 [C][J].** Round 1: 53 jobs in ~76 min at caps 4-6, mean job 357 s. Per round: ~20 + 6 jobs ≈ 30-40 min at 8
  processes (8 on 4 P + 6 E cores runs some jobs on E cores; slower, not wrong). Gate before round 2: re-run one round-1
  job (r5_ft seed 3) at cap 8 alongside 7 others; J, laps and policy hashes must be bit-identical to round 1, else
  stay at 6. QSS batch: ~10 min single process. Critic CV and actor updates: minutes. Stage total: ~2-2.5 h.

## Risks to watch
| risk | metric |
|---|---|
| critic rewards fragility (clean-only bias) | Spearman(clean rate, y_drv residual); clean rate of each round's top 3 vs control |
| winner's curse | wave-1 label minus confirmed 3-seed mean of the top 3 (expect ~+0.2-0.3 s; larger = noise > signal) |
| critic exploitation | claimed vs measured gain; twin gap and projection rate at proposals |
| driven head = "distance to R5" | B9 arm (iv) baseline vs MLP |
| label rule drives the result | rank of top 5 under B1 vs det-only vs sto-only |
| control drift with new seeds | R5 control mean per round; sigma estimates per round |

## What Ibrahim decides (§7 and one more), with recommendations
| item | recommendation |
|---|---|
| Q1 minimum clean count for a driven label (tightens §0.1) | >= 5/10 clean stochastic laps or a det run with >= 3 flying laps; below that the row is QSS-only. And a clean-rate floor of 8/10 for anchors and for any "best setup" claim (R5 fine-tuned: 10/10). |
| QSS batch size | ~1,000 (B5), +~100 per round (B6) |
| driven setups per round | 20 = 2 R5 controls + 12 actor proposals (one per anchor, deduped; fill from the next anchors if dedupe removes some) + 6 perturbations of the incumbent at radius r, chosen by the driven head; plus 6 confirmation jobs (B16) |
| number of rounds | up to 3 (rounds 2-4), with the B17 stop rule |
