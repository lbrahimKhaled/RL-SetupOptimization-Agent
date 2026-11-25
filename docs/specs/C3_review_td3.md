# C3 section 0c (TD3 alignment): architect ruling (rl-architect, 22 Nov 2026)

**Verdict: APPROVE-WITH-AMENDMENTS.** Ibrahim's direction ("build the critics according to the TD3 paper") is binding and 0c implements it soundly. The amendments below make it exact. Where this ruling differs from 0c or C3_review.md, this ruling wins. It **supersedes C3-R9.1, second bullet** (the ascent on q_min).

Tags: [F] formulation or binding decision; [C] read in code; [D] measured read-only; [P] paper; [J] my judgement.

| Item | Verdict |
|---|---|
| 0c.1 interface | APPROVE-WITH-AMENDMENTS (T2) |
| 0c.2 twins | APPROVE-WITH-AMENDMENTS (T1) |
| 0c.3 TD3 layout and reference points | APPROVE-WITH-AMENDMENTS (T3, T4) |
| 0c.4 action smoothing | APPROVE-WITH-AMENDMENTS (T5) |
| 0c.5 optimiser | APPROVE-WITH-AMENDMENTS (T7) |
| 0c.6 T2/T3 twins | APPROVE (T1 applies) |
| 0c.7 TD3 test on Q1 | APPROVE; supersedes R9.1 (T6) |
| Compute | APPROVE-WITH-AMENDMENTS (T8) |

## C3-T1 (MAJOR): TD3 twins = differ only in initialisation
[C] In C2, `train.pretrain` uses one `seed` for three things: the model init, the batch order and the guard draws (`gen = manual_seed(seed)`). `critic_c2.c3_fit` also derives the bootstrap from the twin index. So C2 twins differ in data, order, guard and init.
[P] In TD3 (Alg. 1; TD3.py) the twins share no weights and see the same minibatch and the same target. They differ only in their initialisation.

**Amendment.**
1. **Two seed streams per fit.**
   - Init seed: `seed_of(..., 'init', k)` for twin k.
   - Data seed: `seed_of(..., 'data')`, shared by both twins. It drives the inner split, the batch order, the guard draws and the smoothing noise (T5).
   - Both twins train on the same rows. There is no bootstrap.
2. **No shared parameters.** Each twin has its own copy of:
   - the nuisance module and its `refit_nuisance`;
   - the Barcelona head (C2b);
   - the style encoder W (critic 1);
   - scale and b.
   The nuisance and guard terms are applied to each twin. Test: the two twins have no Parameter object in common, and they differ at initialisation.
3. **Joint training = the summed loss.** One weight decay and one stopping epoch per pair, both chosen on the summed inner-validation MSE of the two twins. Both twins therefore train for the same number of steps, as in TD3.
   Test: the joint loop equals two separate fits with the same data stream, to 1e-6. The loss is separable, so this must hold.
4. **Critic 1.** Twin k is copy-initialised from critic-3 twin k (ARCH 1) and fine-tuned on the same exact rows in the same batch order.
   - The PCA-initialised W and the zero e-columns are identical across the twins. The twins therefore differ only through their inherited weights. Accepted [J].
5. **Bootstrap comparison, reported once.** T0, round E, F_person r0, C2 bootstrap twins vs TD3 twins. Report:
   - pair accuracy and R² gain;
   - twin disagreement |J1 − J2| on training rows and on 2,000 support-box points;
   - referee gain of the q_min ascent.

**Expected effect [J].** Init-only twins disagree less than bootstrap twins. The guard pulls both twins toward the same +1 % off support, which shrinks the disagreement further. So q_min will be close to Q1. In C3, off-support pessimism comes from the guard, not from the twin spread. The report must say this.

## C3-T2 (MAJOR): how the state enters
- **Interface.** `forward(state, action) -> (q1, q2)` and `Q1(state, action)`.
  - state = (s~, ẑ, ĝ) for every critic. action = p (15 knobs in `KNOB_ORDER`).
  - Critic 3 accepts s~ and ignores it: it has no e-columns. s~ is not zero-filled. Test: ∂q/∂s~ ≡ 0 for critic 3.
- **First-layer input** of the TD3 layout: x = [p, ẑ, ĝ, e].
  - e = e_gate · clip(W s~) exists for critic 1 only, with W per twin.
  - Factoring the state through W (rank 2) is still "state at the first layer".
- **Copy-init (ARCH 1)** is unchanged for every T1 network, the reference points included:
  - zero e-columns are added to the first linear layer only;
  - the layer-2 p-columns of a re-injecting net (T3 below) are inherited and frozen.
  The init-equality test (1e-7, with LayerNorm) extends to the reference points.
- **Bundle.**
  - `Q1` = −J of twin 0, including that twin's scale, b, Barcelona head and prior. Twin 0 is fixed at save time.
  - `q_min` keeps its definition.
  - `q` (the twin mean) is kept for reporting only. TD3 code must call `Q1`.
  - `load(require_td3_q=True)` also asserts the twin interface.
  - The JSON records the state order and its dimensions.

## C3-T3 (MAJOR): the "TD3-paper" point needs verification before coding
- 0c says Appendix C shows a layer 2 of (action dim + 400, 300), i.e. the action is fed in again.
- My recollection, **not verified**:
  - TD3 Sec. 6.1 says that, "unlike the original DDPG", the critic receives state and action at the first layer;
  - the layer-2 action injection is the original-DDPG layout (`DDPG.py` in the same repo).
- Until verified, this point is not a fact (Needs web-researcher, below).

**Amendment.**
1. Point (a) follows exactly what Appendix C shows.
   - With re-injection: x → Linear(400) → act → concat p → Linear(300) → act → Linear(1).
   - Without it: 400-300 with concatenation at the input only.
2. **Neither reference point enters the R7 grid, the line or its SE rule.**
   - They are fixed points, recorded with the R7.4 quantities on the F_person r0 selection set.
   - Settings: weight decay 0 (0c.5), guard on, twins.
3. **Variants.**
   - The literal ReLU points have no LayerNorm.
   - The SiLU + LayerNorm variants use Linear → LN → SiLU on the hidden part. The re-injected p is concatenated after the activation.
   - Both variants use PyTorch default init on every layer (TD3.py), so only the activation and LN differ. The R7 grid keeps C2's init.
4. Measured parameter counts at input 25: 400-300 with re-injection 135.5k; 256-256 72.7k.

## C3-T4 (MAJOR): ReLU vs SiLU + LayerNorm in the selection rule
1. **T1 candidates in R9/R10:**
   - T1 at the line (SiLU + LN, R7);
   - the four reference points (paper/code × ReLU/SiLU+LN).
   Each goes through the B23 ladder as critic 1 (R10.1).
2. **Rounds.** The reference points run on round E only. The referees are round E, and the line model already covers round T.
3. **Eligibility for the reference points** (R10.2) is computed on F_person r1–r2, round E. They do not get the full C2 suite. If one of them wins, the full C2 evaluation is run on it before delivery.
4. **Parameter count for every tie-break** excludes the LayerNorm affine parameters, so that LN does not count as "bigger".
5. **Activation tie-break.** At equal size, when the CI of the ReLU vs SiLU+LN difference includes 0, the default is **SiLU + LN** [J].
   - Reason: Q is bounded off support (RLPD arXiv:2302.02948 Sec. 4.2).
   - In production the actor is not frozen by the R9 distance budget.
   - Ibrahim may override this default (Q1 below).
6. **Reporting.**
   - R7.4's off-support ‖∂q/∂p‖ and the fraction of knobs at ±1 are reported per activation.
   - The R15 hard-rule test applies to the ReLU points. A knob with zero gradient (dead units) fails the test.

## C3-T5 (MAJOR): action smoothing is TD3-inspired, not TD3
- [P] TD3 smooths the target action a′ of the next state (Sec. 5.3). At γ = 0 that term does not exist.
- The variant is input-noise regularisation of the regression, which is equivalent to a Tikhonov smoothness penalty [P, Bishop 1995, Neural Computation 7(1)]. The report labels it "TD3-inspired".

**Amendment.**
1. **Where the noise goes.**
   - Noise ε ~ N(0, 0.2²), clipped to ±0.5, then p + ε clipped to [−1, 1].
   - It is applied to the critic's p input in the regression term only.
   - The nuisance p-blocks (B22), the guard's source p, the support low/high and validation all see clean p. Early stopping uses clean p.
2. **Draws.** One draw per batch, shared by both twins (TD3 computes the target noise once for both critics). The draw comes from its own generator, so that the init, the batch order and the guard are bit-identical with the noise on and off.
3. **Target.** The variant runs on the R10 winner, whatever trial it comes from. It is pre-registered in `bars.json`:
   - adopt "on" iff the primary metric (Q1 ascent) improves with paired CI low > 0 **and** the "on" model stays eligible (R10.2);
   - otherwise "off".
4. **Report** the median within-cell pair ‖Δp‖₂ and ‖Δp‖∞. If σ = 0.2 is of the same order, a loss of pair accuracy is expected (attenuation of the within-cell differences).

## C3-T6 (MAJOR): the TD3 test ascends on Q1 (supersedes R9.1, second bullet)
[F] The TD3 actor follows ∇Q1 (Alg. 1; TD3.py `critic.Q1`).
1. **Q1 is the objective of** the R9.7 primary metric, the R9.7 floor, the R10 winner, the claimed gain and the lookup control.
2. **The q_min ascent** is a secondary report, with its referee gain next to Q1's. Its gradient also switches between twins.
3. **Seeds.** The twin-0 init seed varies across the 10 runs (`seed_of(split, role, 'init', 0)`), so the metric averages over Q1 init draws.
4. Random, placebo and ensemble add-on: unchanged.

## C3-T7 (MINOR): optimiser and regularisation
- Adam lr 1e-3 and batch 256: approved.
- "No critic regularisation" (Table 3) is read as **no weight decay**. It applies to the reference points only. The R7 grid keeps its weight-decay grid, which contains 0.
- The guard, early stopping and the C2 input standardisation (p, ẑ, s~ transform) stay. They are C2 data and offline rules, not network choices.
- No gradient clipping.

## C3-T8 (MINOR): compute
[D] Adam step, batch 256, 1 thread, one twin (ms):

| Network | ReLU | SiLU + LN |
|---|---|---|
| 400-300 with re-injection | 0.48 | 1.06 |
| 256-256 | 0.35 | 0.78 |

C2 GroupCritic: 0.22 ms.

[J] Added cost, 1-thread:
- reference points (r0 sweep record, r1–r2 eligibility, 10-run TD3 test, twins and ladder): about 1.0–1.5 h;
- smoothing variant: about 0.2 h;
- bootstrap comparison: about 0.1 h;
- TD3-way twins and the Q1 ascent: no added cost.

New total ≈ 10 h on 1 thread, about 4 h wall at 4 workers (range 3–5.5 h). That is under 6 h, so no cut is planned.

**ARCH 6 cut list.** Insert after item 4: "the SiLU + LN variant of the TD3-paper point".
Never cut:
- the two literal ReLU points;
- the TD3-code SiLU + LN point (it gives the paired activation comparison at equal size);
- the Q1 ascent.

## Risks to watch
| Risk | Metric that reveals it |
|---|---|
| q_min carries no pessimism with init-only twins | twin disagreement on support / off support; q_min vs Q1 referee gain (T1.5, T6) |
| A ReLU critic gives a run-away or a piecewise-flat gradient | off-support ‖∂q/∂p‖; fraction of knobs at ±1; claimed − referee gap |
| Smoothing washes out the setup ranking | pair accuracy on vs off; within-cell Δp vs σ |
| Winner's curse among 5 T1 candidates | r0 vs r1–r2 gap; winner's margin vs its paired CI |
| One Q1 init draw decides the actor's path | spread of the Q1-ascent referee gain across runs |

## Questions for Ibrahim
1. **Activation tie-break (T4.5).** When ReLU and SiLU + LN tie at equal size, should the default be SiLU + LN (my recommendation, bounded off support) or the literal TD3 ReLU?

## Needs web-researcher
1. TD3 arXiv:1802.09477, Appendix C critic table and Sec. 6.1: is the action fed again at layer 2 ("(action dim + 400, 300)"), or only at the first layer? Is the re-injection the original-DDPG layout (`DDPG.py`)? Quote the exact rows. (Blocks T3 point (a) only.)

## Lead resolution of C3-T3 (22 Nov 2026)
Checked directly in the arXiv:1802.09477 PDF, Appendix C ("DDPG Network and Hyper-parameter Comparison"):
- "DDPG Critic Architecture": (state dim, 400) ReLU, (action dim + 400, 300) ReLU, (300, 1).
- "Our Critic Architecture": (state dim + action dim, 400) ReLU, (action dim + 400, 300) ReLU, (300, 1).
So the TD3 paper's own critic takes the action at the first layer AND again at layer 2 (DDPG takes it at layer 2 only). Section 0c's TD3-paper point stands as written. The official code (TD3.py) takes it at the input only, 256-256 (the TD3-code point). T3 is resolved; the paper point is unblocked.
