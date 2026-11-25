# Overnight report, 22–23 Nov 2026: C3 critic result and the A1 TD3 actor

Ibrahim delegated the decisions of this stage before going to sleep. This file lists what was decided, why, and
which alternatives were set aside. Details: `docs/results/critic_c3.md`, `docs/specs/A1_setup_actor.md`,
`docs/specs/A1_review.md`, `docs/research/td3_setup_actor.md`, `docs/results/actor_a1.md`.

## 1. C3 critic: outcome

- **Winner: T0|E**, the C2 critic design retrained on all five games (21,867 rows). 1,012 parameters.
  No new architecture beat it: the fused network (T1), the bigger heads (T2) and the TD3-paper layouts tie or
  lose on the TD3 test and on pair accuracy. The segment critic (T3) fails the floor.
- **Size line:** the capacity sweep picked small networks on round E (T1: 16×1, T2: 32×1). Bigger networks did not
  predict held-out data better.
- **The setup signal is small.** Following T0|E's Q1 slope gains +0.021 % lap time [0.015, 0.026] by the
  independent referees, while the critic claims 0.53 % at the same points (about 26× overclaim). This is no
  better than picking the best real setup of the context (lookup: +0.022 %).
- **Your decisions applied:** query game = uniform; ReLU wins ties; no actor inside C3.

### Needs your judgement (C3)
1. **Placebo bar missed (C3-R17).** A T0 critic trained on shuffled setups still ranks pairs at 0.558 (chance 0.5);
   the real T0 gets 0.584. QA traced it to the off-support guard, not a leak (guard off → 0.510). So most of T0's
   pair accuracy comes from "unusual setups are slower", not from which knob values are faster. By the rule it was
   reported, not tuned. T1 and T2 pass this bar.
2. **Coast diff lock has no effect in OCD** (no engine braking), but the critic learns an effect from the games.
   It stays in (hard rule); your call whether OCD should get engine braking or the knob should be frozen in OCD runs.
3. "Open" diff maps to 0 in F1 2020/23 but 0.10 in F1 24/25/26 (menu minimum labelled "Unlocked").
4. One corner of the data's setup box triggers OCD's rear lift clamp (handled in the actor, see D8).
5. T3's pre-registered aux-off switch was not run (T3 fails anyway); two report tables (all-Spain Barcelona,
   F1 2020 query game) were not produced.

## 2. A1 TD3 actor: decisions taken overnight

The actor maps (driver style, track summary, game flag) → all 15 knobs. It is trained offline against the frozen
C3 critic; no simulator. Each row: what was chosen, why, what was set aside and why.

| # | Decision | Why (source) | Alternatives set aside (why) |
|---|---|---|---|
| D1 | TD3's actor update at γ = 0 on the frozen critic: loss = −λ·score + anchor term. No target networks, no delayed updates, no target smoothing, no exploration noise. | With γ = 0 and a frozen critic these parts do nothing. One-step regularised policy improvement is the matching setting (Brandfonbrener et al. 2021). | Full TD3 machinery: extra hyperparameters with no effect. |
| D2 | Critic = C3 winner T0|E critic 1, frozen. | Pre-registered C3 selection. | TD3-paper layout (tie, 134× the parameters, ineligible); T2|E (lower primary). Because of the placebo issue, every actor arm is also trained against a placebo critic and must beat it. |
| D3 | Always keep an anchor to real setups. Two kinds tested: the row's own setup (TD3+BC), and the nearest of the critic's top 25 % setups of the same game and layout. References: anchor only (no critic term), and critic only (no anchor). | The anchor is what makes offline actors work (removing it cost ReBRAC −84 %); DDPG+BC beat AWR-style extraction in 15/16 settings (Park et al. 2024). Our data are full of mediocre setups, so anchoring to the good ones avoids pulling toward the average (Decision Transformer: top-10 % BC 56.7 vs plain BC 39.5). "Nearest of a set" avoids averaging two different good setups. | AWR/IQL extraction (stays inside the data hull); KL/MMD constraints (no gain over a plain distance anchor in BRAC); density-model constraints like SPOT (needs a generative model, only if anchors fail); diffusion policies (second model class, stochastic, slow; overkill for 15 knobs). |
| D4 | Anchor/critic balance: λ = α·D*/(7.5·G), so α means "how far from real setups the actor may move", in units of the support distance D*. α ∈ {0.25, 0.5, 1, 2, 4}. | My first choice (TD3+BC's normalisation by the critic's batch spread) failed in the architect's probe: the anchor did nothing at any α and 83–88 % of knobs went to the box edge. TD3+BC's own mean-|Q| rule is wrong for our critic because q is a gap centred near 0. | mean-|Q| (TD3+BC); batch-std (failed probe); per-context centring (does not change the gradient). |
| D5 | Score = Q1 (twin 0) primary, min(Q1, Q2) as an arm; tie → Q1. | You asked to follow the TD3 paper, whose actor ascends Q1. The literature mildly prefers the min; no paper shows either is better, and in C3 they tied (0.0206 vs 0.0222), so both are tested. | Ensemble lower bound (no gain in C3's ensemble add-on). |
| D6 | Actor = MLP 2×256 ReLU, inputs concatenated, no LayerNorm, tanh output scaled into the range of real setups; Adam 3e-4, batch 256, fixed 20k steps. | TD3 code and TD3+BC/ReBRAC use 256-wide actors at 3e-4; actor scaling gave no benefit in SimBa and BRO; output is only 15-D. tanh into the data range keeps proposals inside real setups' per-knob range. | TD3-paper 400-300 (no reason for 15 outputs); bigger/LayerNorm actor (no evidence); clipping (zero gradient at the edge). |
| D7 | Half of each batch uses the uniform game flag, scored by the critic at uniform. | Your deployment query is uniform; an actor never trained on it would output an untrained interpolation. | Own flag only; averaging five one-game critics (a different meaning of "uniform" than your decision). |
| D8 | Feasibility: anti-roll bar K_b ≥ 0 and OCD's rear lift clamp as smooth penalties during training; at output, OCD's own checks are the authority, and an infeasible proposal is moved back toward its anchor until feasible. | Penalty + projection is the cheap, reliable recipe (Kasaura et al. 2023); the lift clamp came from the C3 OCD compliance check. | Optimisation layers (cost); reparameterising the constraint (no simple closed form). |
| D9 | Selection on one half of the drivers, all winner numbers reported on the other half; gates: beats the placebo actor and a distance-matched random move, ≥ 95 % feasible, median distance ≤ D*, positive at the uniform flag. Ties → smaller α (closer to data). | 23 arms chosen on the same measure would inflate the winner (winner's curse); referees are unreliable far from data. | Selecting and reporting on the same contexts. |
| D10 | Deliver 5 seeds; each seed's Barcelona proposal goes forward as a candidate. No averaging. | Several candidates per context for the simulator stage; averaging outputs averages modes. | Multi-head actor (for A2 if seeds disagree a lot). |

Not done tonight (next stage A2, needs your input): simulator evaluations in OCD/AC with the driving agent,
critic and actor fine-tuning on those, CMA-ES/BO baselines (warm-started from the data and from the actor, same
budget), the driving agent's own style vector as the actor's input.

## 3. A1 results (23 Nov, details in `docs/results/actor_a1.md`)

- Ran at 10k steps (20k did not fit the time budget); 690 jobs, all 10 person splits.
- **Winner: top-set anchor, α = 1, Q1** (tied with q_min; the rule takes Q1). Confirmed on the held-out REP half.
- Referee gain over the driver's own setup: +0.035 % lap [0.027, 0.043] on REP. It beats the placebo-critic actor
  (+0.045), a random step of the same length (+0.037), the C3 lookup (+0.010) and the C3 per-context ascent (+0.010).
- 97 % of outputs feasible before projection; median distance 0.92 D* (inside the data's support).
- The critic still claims about 15× what the referees confirm (0.53 % vs 0.035 %).
- Anchor-free actors drift 2.6 D* from the data and do no better than the placebo: the anchor is essential.
- Only 7 of 10 splits have a qualifying referee; the gain rests mostly on the GBT referee.
- Delivery: 5 seeds, 40 Barcelona proposals in OCD units, all feasible. Front ride height sits at its lower bound
  (20 mm) in every proposal.

## 4. After the night (23 Nov)

- C4 data cleaning (Ibrahim's request): deduplicated, median of repeated laps, presets capped, Time Trial and
  all-session builds. No measurable change in ranking; the placebo problem persists. TD3's Q stays C3 T0.
  Details: `docs/results/critic_c4.md`.
- A2 OCD pilot started on branch `a2-pilot`: ~50 setups (controls, actor proposals, critic lookup, random,
  one-knob) driven by the R5 driver after a 20k-step fine-tune each.
