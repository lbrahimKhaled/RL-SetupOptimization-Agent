# Setup critic architecture for a gradient-following (TD3, gamma=0) actor

Date: 2026-11-22. Author: web-researcher subagent.
Conventions: "Source says" = quoted or paraphrased from the source I opened (section/table given).
"Reading" = my interpretation. UNVERIFIED = I could not open the primary source or the detail
was not on the page I opened; do not rely on it without checking.
Caveat on access: for several papers only the arXiv abstract page was opened (flagged
"abstract only"). Full-text numbers come from ar5iv / arXiv HTML renderings.

Framing (reading): with gamma = 0 and action = setup p, the TD3 actor is amortised gradient
ascent on Q(p | s, z, g). That is the offline model-based optimisation (MBO) problem:
"find x maximising an unknown f using only a static dataset and a learned proxy f_hat",
made conditional on a context c = (s, z, g). The actor adds amortisation (one network solves
many contexts) but not a new failure mode, so the MBO literature transfers directly.
Amos, "Tutorial on amortized optimization" (arXiv:2202.00665) lists RL among the application
areas of amortised optimisation (abstract only; the "actor = amortised optimiser" mapping is
my reading).

---------------------------------------------------------------------------------------------

## 1. Offline MBO / surrogate exploitation

### 1.1 The failure mode (source says)
- Design-Bench (Trabucco, Geng, Kumar, Levine, 2022, arXiv:2202.08450, Sec. 2): optimising
  against a learned proxy "will produce out-of-distribution designs that "fool" f_hat(x) into
  outputting a high value." Sec. 6: gradient-ascent methods "are susceptible to producing
  invalid solutions".
- COMs (Trabucco, Kumar, Geng, Levine, ICML 2021, arXiv:2107.06882, Sec. 6.1-6.2, Fig. 3):
  a naive objective model "is prone to falling off-the-manifold of valid inputs" and
  "soon degrades in performance with more steps"; overestimation "will erroneously drive the
  optimization procedure towards out-of-distribution, invalid, and low-valued design".
- Offline MBO review (Kim, Gu, Yuan, Yun, Liu, Bengio, Chen; arXiv:2503.17286, TMLR 2026):
  names this "objective hacking (reward hacking)" and lists "causal graphical surrogates" and
  surrogate uncertainty as open directions. (Search snippets / abstract only; full text not
  opened.)
- Xu, Zhang, Li, Du, Kawarabayashi, Jegelka, "How Neural Networks Extrapolate"
  (arXiv:2009.11848, abstract): "ReLU MLPs quickly converge to linear functions along any
  direction from the origin." Reading: off the data support, an MLP critic's dQ/dp tends to a
  constant direction, so unconstrained ascent keeps walking in a straight line until it hits
  the [-1,1] box. Our 15 knobs being clipped to the box bounds is the expected symptom.

### 1.2 How bad naive gradient ascent is, in numbers
Design-Bench Table 2: 100th percentile of K=128 candidates, normalised so 1.0 = best design in
the full hidden dataset, mean +- std over 8 trials. "Grad." = T=200 steps of
x <- x + alpha*grad f_hat(x) from the top-128 training designs; Grad. Min / Mean = 5-model
ensemble min / mean (Sec. 6; Sec. 7: inputs and outputs z-scored, alpha scaled by sqrt(d)).
Training sets have the top designs removed (Ant/D'Kitty: top 40% removed; Superconductor: 80th
percentile subset; App. A).

| Method | Superconductor | Ant | D'Kitty | Hopper |
|---|---|---|---|---|
| Grad. ascent | 0.518 +- 0.024 | 0.293 +- 0.023 | 0.874 +- 0.022 | 1.035 +- 0.482 |
| Grad. Min (5-ens) | 0.506 +- 0.009 | 0.479 +- 0.064 | 0.889 +- 0.011 | 1.391 +- 0.589 |
| Grad. Mean (5-ens) | 0.499 +- 0.017 | 0.445 +- 0.080 | 0.892 +- 0.011 | 1.586 +- 0.454 |
| COMs | 0.439 +- 0.033 | 0.944 +- 0.016 | 0.949 +- 0.015 | 2.056 +- 0.314 |
| CMA-ES | 0.465 +- 0.024 | 1.214 +- 0.732 | 0.724 +- 0.001 | 0.604 +- 0.215 |

Reading:
- On Ant, naive gradient ascent reaches 0.29 while conservative training reaches 0.94:
  exploitation can cost most of the achievable gain.
- A 5-member ensemble (min or mean) recovers only part of it (0.29 -> 0.45-0.48).
- On Superconductor naive GA is the best of these: conservatism is not free; pessimism costs
  some upside when the proxy is decent.
- Design-Bench notes GA is sensitive to input normalisation and the step count T (Sec. 7).

### 1.3 Fixes and how much they buy
Different papers re-run baselines with different seeds/protocols; compare within one table only.

COMs - Conservative Objective Models (arXiv:2107.06882, ICML 2021).
- Source says (Eq. 4): loss = alpha*(E_{x~mu}[f_hat(x)] - E_{x~D}[f_hat(x)]) + 0.5*E_D[(f_hat(x)-y)^2],
  where mu = designs reached by T=50 gradient-ascent steps from data points (Eq. 3, Alg. 1),
  step eta = 0.05*sqrt(d) for continuous tasks (Table 3). alpha is a Lagrange multiplier keeping
  E_mu[f_hat] - E_D[f_hat] <= tau, tau = 0.5 for continuous tasks, "not tuned per task"
  (Sec. 3.3, Eq. 6); dual lr 0.01. Model: 2 x 2048 Leaky-ReLU MLP, inputs and outputs z-scored
  (Sec. 3.4, App. A.2). Test time: start at best dataset point, T = 50 steps; the same T as in
  training "so the optimiser only queries regions where the model is trained to be conservative".
- Gains (Table 1): Ant 0.293 -> 0.944, Hopper 1.035 -> 2.056, D'Kitty 0.874 -> 0.949,
  Superconductor 0.518 -> 0.439 (worse). "much more stable to the choice of number of gradient
  ascent steps" (Sec. 6.2, Fig. 3).

RoMA - Robust Model Adaptation (Yu, Ahn, Song, Shin; NeurIPS 2021; arXiv:2110.14188).
- Source says (Sec. 2.2-2.3): (a) pre-train with Gaussian input noise plus adversarial weight
  perturbation (min_theta max_{||theta_l - theta~_l||_F <= eps*||theta_l||_F} MSE); (b) at each
  solution step, adapt the model to minimise ||grad_x f(x)|| at the current candidate plus
  alpha*(f(x;theta~) - f(x;theta_prev))^2: "we found such a regularization to be more effective
  as it directly regularizes the gradient used for updating the solution." Model: 3-layer MLP,
  width 64, softplus activation; grad clip 1.0; T = 300; alpha = 1; eps = 0.0005 or 0.005.
- Gains (RoMA Table 1, raw scores): Ant GA 399.9 -> 468.5 (COMs 378.8); Hopper 1050.8 -> 2466.5;
  Superconductor 89.6 -> 103.9 (COMs 110.0); D'Kitty 390.7 -> 384.3 (no gain).
  Ablation, Hopper (Table 3): full 2466.5; gradient-norm term only 2183.4; consistency only 2081.9.
- Note: in the later RaM re-run (below) RoMA is much weaker (Ant 0.430), i.e. its gains did not
  reproduce robustly.

NEMO (Fu & Levine, ICLR 2021, arXiv:2102.07970): normalised-maximum-likelihood approximation
giving conservative OOD estimates. Abstract only; no numbers extracted.

BDI (Chen, Zhang, Fu, Liu, Coates; NeurIPS 2022; arXiv:2209.07507): forward mapping (design ->
high score) plus backward mapping (design must "explain" the static data), closed-form via the
NTK of an infinite-width net. Abstract only.

ICT (Yuan, Chen, Liu, Neiswanger, Liu; NeurIPS 2023; arXiv:2309.11600) and Tri-mentoring
(Chen, Beckham, Liu, Liu, Pal; NeurIPS 2023; arXiv:2309.11592): three proxies, mean = final
proxy; proxies exchange pairwise / pseudo-labels near the current design. Abstract only.
ICT: "best mean rank of 3.1 and median rank of 2, among 15 methods".

RaM - learning to rank (Tan, Xue, Lyu, ..., Qian; ICLR 2025; arXiv:2410.11502;
github.com/lamda-bbo/Offline-RaM). Source says a surrogate "does not need precise score
predictions; it needs to preserve the ordering". Same 2x2048 ReLU MLP trained with RankCosine
(pairwise) or ListNet (listwise) loss; GA with eta = 1e-3, T = 200 from the best data point
(Sec. 4.1). RaM Table 2 (re-run of all baselines, 100th pct, normalised):

| Method | Ant | D'Kitty | Superconductor |
|---|---|---|---|
| Grad. ascent (MSE) | 0.273 | 0.853 | 0.510 |
| COMs | 0.916 | 0.949 | 0.460 |
| RoMA | 0.430 | 0.767 | 0.494 |
| BDI | 0.963 | 0.941 | 0.508 |
| ICT | 0.915 | 0.947 | 0.494 |
| Tri-mentoring | 0.891 | 0.947 | 0.503 |
| RaM-ListNet | 0.949 | 0.962 | 0.517 |

Mean rank over 22 methods: RaM-ListNet 2.2, RaM-RankCosine 2.7, BDI 5.9.
(RaM Table 3, "replace MSE with ListNet inside existing methods", as extracted showed only
+1.7 to +4.3 % for GA, which I could not reconcile with 0.273 -> 0.949 in Table 2. Treat Table 3
as UNVERIFIED until re-read.)

MATCH-OPT - gradient matching (Hoang, Fadhel, Deshwal, Doppa, Hoang; ICML 2024,
PMLR 235:18374-18393; arXiv:2503.01883; github.com/azzafadhel/MatchOpt).
- Source says (Thm 3.2): for an l-Lipschitz, mu-smooth objective g, the gap after m gradient
  steps of size lambda on the surrogate vs on g is bounded by
  m*lambda*l*(1+lambda*mu)^(m-1) * max_x ||grad g(x) - grad g_phi(x)||.
  I.e. for gradient-based search what matters is gradient error, not value error.
- Loss (Eq. 12, 14): for data pairs (x, x'), match the observed difference y - y' to
  (x'-x)^T * integral_0^1 grad g_phi(x + t(x'-x)) dt (discretised, kappa = 5 points), plus a
  value MSE term. Pairs come from monotone "trajectories" through the data. Model: Leaky-ReLU
  MLP 512-128-32-1; search: 150 Adam steps, lr 1e-3 for continuous tasks.
- Results (Table 1, 100th pct): Ant GA 0.271 -> 0.931; D'Kitty 0.895 -> 0.957;
  Hopper 0.780 -> 1.572 (COMs 2.270); Superconductor 0.699 -> 0.732.

IGNITE - sharpness regulariser (Dao, Nguyen, Truong, Hoang; NeurIPS 2024; arXiv:2503.04242;
github.com/cuong-dm/IGNITE): model-agnostic; adds surrogate sharpness as a training
regulariser; theory: lowering sharpness on the data lowers it off-data; "up to 9.6%"
improvement on top of existing methods. Abstract only.

Reward-model analogues (same problem, LLM setting):
- Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization" (arXiv:2210.10760;
  venue not shown on the page I opened). Gold-RM/proxy-RM protocol: a fixed "gold" model labels
  data, proxies are trained on those labels, and the gold score is tracked as the policy is
  optimised against the proxy (Sec. 2.1). Gold score vs d = sqrt(KL) follows
  R_bon(d) = d(alpha - beta*d) and R_RL(d) = d(alpha - beta*log d): it rises, peaks, then falls.
  Larger proxy RMs give smaller beta ("smooth decrease in beta ... with increased RM size",
  Sec. 4.2.2); "more data leads to better gold scores and less goodharting" (Sec. 3.3); below
  ~2,000 comparisons, proxies were near chance (Sec. 3.3). The KL penalty acted like early
  stopping and did not improve the frontier (Sec. 3.6).
- Coste, Anwar, Kirk, Krueger, "Reward Model Ensembles Help Mitigate Overoptimization"
  (ICLR 2024, arXiv:2310.02743, abstract): with 25% label noise added, worst-case (WCO) and
  uncertainty-weighted (UWO) ensemble objectives "practically eliminate overoptimization" for
  best-of-n, with "performance gains of up to 70%"; for PPO, "ensemble-based conservative
  optimization always reduces overoptimization".

### 1.4 Section-1 reading
- Across 2021-2025 results: plain MSE regression + plain gradient ascent is the worst or
  near-worst family on tasks where the data does not cover the optimum (Ant: ~0.27-0.29 vs
  ~0.9+ for conservative / ranking / gradient-aware methods).
- The big jumps come from changing the surrogate's training objective (COMs, RaM, MATCH-OPT,
  BDI). Ensembles alone give modest gains in Design-Bench; in the noisy-label RM setting
  (Coste et al.) ensembles with a pessimistic aggregate help a lot.
- Our within-driver pair-ranking accuracy of ~0.58 means the setup signal is weak relative to
  driver noise. That is the regime where exploitation is most likely (compare Gao et al.:
  proxies trained on little data are near chance and over-optimise more). The critic's dQ/dp is
  mostly fitted noise unless it is strongly regularised.
- Observational confound (reading): stronger drivers may prefer certain setups. Conditioning on
  s reduces this but does not remove it, so dQ/dp can partly encode "who uses this setup"
  rather than "what this setup does". No source opened quantifies this for our case.

---------------------------------------------------------------------------------------------

## 2. Critic architecture choices that matter for the actor gradient

### 2.1 Pessimism: twin-min, ensembles, mean - k*std
- TD3 (Fujimoto, van Hoof, Meger; arXiv:1802.09477; venue not on the page I opened), Sec. 4.2:
  the policy optimised against Q "will generally overestimate the true value"; clipped double Q
  takes the min of two critics. Sec. 5.3, target policy smoothing: "similar actions should have
  similar value", noise sigma = 0.2 clipped at 0.5 (Sec. 6.1). Critic 400-300 ReLU (Sec. 6.1).
- SAC-N / EDAC (An, Moon, Kim, Song; NeurIPS 2021; arXiv:2110.01548):
  - Sec. 3, Eq. 3 (Royston approximation): E[min_j Q_j] ~ m - Phi^-1((N - pi/8)/(N - pi/4 + 1)) * sigma;
    "using the clipped Q-value is similar to penalizing the ensemble mean ... with the standard
    deviation scaled by a coefficient dependent on N."
    My arithmetic from Eq. 3: k(N=2) ~ 0.60, k(5) ~ 1.19, k(10) ~ 1.56. So our twin-min is a
    mild pessimism of about 0.6 sigma.
  - Fig. 2b: "the Q-value predictions for the OOD actions have a higher variance."
  - SAC-N needed N = 200-500 critics on Hopper (Sec. 5.1, Table 4). EDAC adds a term that
    penalises alignment of the members' action-gradients,
    (eta/(N-1)) * sum_{i!=j} <grad_a Q_i, grad_a Q_j> (Sec. 4, Alg. 1; eta in {0, 1, 5} on Gym),
    and needs "less than 50" critics on Hopper: "down to a tenth" (abstract, Fig. 5).
  - Reading: EDAC is the one ensemble method whose regulariser acts directly on the quantity our
    actor consumes (dQ/da). With weak data, members that agree on Q but disagree on dQ/dp off
    support is exactly what we want the pessimistic aggregate to see.
- REDQ (Chen, Wang, Zhou, Ross; ICLR 2021; arXiv:2101.05982, abstract): ensemble + min over a
  random subset in the target + UTD >> 1. N and M values not extracted (UNVERIFIED here).
- RLPD (Ball, Smith, Kostrikov, Levine; arXiv:2302.02948): ensemble E = 10, target = min over a
  random subset of Z = 2 (sometimes 1) (Alg. 1, Table 1); "ensembling" was the strongest critic
  regulariser among those tested (Sec. 5.1).
- MOPO (Yu, Thomas, Yu, Ermon, Zou, Levine, Finn, Ma; NeurIPS 2020; arXiv:2005.13239, abstract):
  rewards "artificially penalized by the uncertainty of the dynamics"; optimises a lower bound
  on true return. The exact penalty form was not on the page I opened (UNVERIFIED).
- BRO (Nauman, Ostaszewski, Jankowski, Milos, Cygan; NeurIPS 2024 spotlight; arXiv:2405.16158):
  with a regularised large critic they "disable CDQ and use the ensemble mean instead of the
  minimum" (App. B.6); "using risk-neutral Q-value approximation in the presence of network
  regularization unlocks significant performance improvements" (Sec. 2.2). Reading: this is an
  online, TD-bootstrapped result where pessimism also slows exploration. Our setting is offline
  and one-step with no exploration, so the Design-Bench / Coste et al. evidence for pessimism
  is the more relevant one.

### 2.2 Size, depth and normalisation
- Bjorck, Gomes, Weinberger, "Towards Deeper Deep RL with Spectral Normalization" (NeurIPS 2021,
  arXiv:2106.01151): larger modern networks are unstable in actor-critic RL and "taking the
  gradients through the critic is the cause of this instability" (Sec. 1; the evidence is
  correlational: gradient-norm spikes in Fig. 3, top singular value growth in Fig. 5).
  DDPG, 0.5M frames, Table 1, MLP (2x1024) / modern residual (4 blocks) / modern + SN:
  walker walk 477 / 6 / 740; hopper stand 404 / 3 / 797; cup catch 967 / 107 / 975.
  SN goes on "each linear layer except the first and last" (Sec. 5.1), so the network is not
  globally 1-Lipschitz (App. C). A 4-layer MLP also improves with SN (App. A, Fig. 7).
- BRO (arXiv:2405.16158): BroNet = dense -> LayerNorm -> ReLU, then residual blocks of two
  dense+LayerNorm layers; default width 512, 2 blocks (~5M params), up to 26M (Sec. 2.2,
  Table 7). "Each fully connected layer is augmented with Layer Norm, which is essential to
  unlocking scaling" (Fig. 5). For a vanilla dense net, "increasing the model capacity ... can
  lead to performance degradation beyond a certain model size" (App. B.3). Dog tasks (Table 1):
  BroNet 763.5, spectral-norm net 73.5, vanilla MLP 167. Scaling the actor did not help: "we
  did not find benefits from scaling the actor networks" (Sec. 2.2).
- RLPD (arXiv:2302.02948, Sec. 4.2): with LayerNorm, ||Q(s,a)|| <= ||w||: "the Q-values are
  bounded by the norm of the weight layer, even for actions outside the dataset." Fig. 3 (toy
  regression): a 2-layer ReLU MLP without LayerNorm extrapolates without bound outside the data,
  with LayerNorm it is bounded. Removing LayerNorm "results in collapsed performance" on
  expert-only Adroit (Sec. 5.1). Critic width 256, 2-3 layers (Table 1, Sec. 4.4).
- CrossQ (Bhatt et al.; ICLR 2024; arXiv:1902.05605, abstract): BatchNorm in actor and critic,
  no target networks, UTD = 1. Reading: BatchNorm makes dQ/dp depend on batch statistics during
  training. For a gradient-following actor I would prefer LayerNorm (per-sample) for this reason.
- ReBRAC (Tarasov, Kurenkov, Nikulin, Kolesnikov; arXiv:2305.09836, abstract): TD3+BC plus
  "seemingly minor design choices" gives state-of-the-art results among ensemble-free offline RL
  methods. Which choices mattered (e.g. critic LayerNorm, depth) was not on the abstract page
  (UNVERIFIED here).
- Gao et al. (arXiv:2210.10760, Sec. 4.2.2): larger proxy reward models over-optimise less
  (smaller beta). Reading: "bigger" is not inherently worse for the optimiser. The RL evidence
  says bigger is worse unless normalised (Bjorck; BRO App. B.3) and better when normalised. A
  bigger unnormalised MLP on 20k noisy rows is the risky option.

### 2.3 Activation and smoothness
- No source I found compares SiLU vs ReLU vs tanh specifically for the quality of a critic's
  action-gradient in DPG/TD3. Indirect evidence:
  - Xie, Tan, Gong, Yuille, Le, "Smooth Adversarial Training" (arXiv:2006.14536, abstract): "the
    widely-used ReLU activation function significantly weakens adversarial training due to its
    non-smooth nature"; smooth replacements raise ResNet-50 robustness from 33.0% to 42.3%
    with +0.9% accuracy. This concerns input-gradient quality, the same object the actor uses.
  - PAVE (Lee, Kwak, Kim, Hwang; arXiv:2601.22970, Jan 2026, venue unconfirmed) uses SiLU in
    the critic "to keep it C^2" for Hessian penalties.
  - RoMA uses softplus (Sec. 4). COMs, RaM and MATCH-OPT use (Leaky-)ReLU and still work, so
    the training objective dominates the choice of activation.
- Reading: SiLU and softplus remove the piecewise-constant gradient of ReLU, which helps a
  small actor step size. They are still asymptotically linear (SiLU(x) -> x), so they do not
  stop off-support run-away (Xu et al.). tanh saturates, so the gradient vanishes off support
  and the actor stalls instead of running away. That is safer but can also stall on support.
  Keep SiLU.

### 2.4 Gradient penalties, noise, curvature (regularising dQ/dp directly)
- RoMA input-gradient-norm penalty at candidate points plus Gaussian input noise (Sec. 2.2-2.3).
- IGNITE sharpness regulariser (abstract only).
- TD3 target smoothing: "similar actions should have similar value" (Sec. 5.3). The gamma=0
  analogue (reading) is to add noise to p when training the critic.
- PAVE (arXiv:2601.22970, Eq. 11-16): critic-only regularisers. (i) Mixed-partial:
  E||grad_a Q(s+eps,a) - grad_a Q(s,a)||^2. (ii) Consistency across consecutive states.
  (iii) Curvature: E[max(0, v^T Hess_aa Q v + delta)] (Hutchinson estimator), which keeps Q
  concave in the action. The paper's analysis bounds policy sensitivity by the ratio of the
  mixed partial to the action curvature. TD3 Walker: return 4868 -> 5563 and smoothness score
  1.976 -> 1.272 (Table 1). Training is ~4x slower (Table 5). Six Gym/MuJoCo tasks, 5 seeds;
  the evidence base is small.
- MAGE (D'Oro & Jaskowski; NeurIPS 2020; arXiv:2004.14309, abstract): critics trained only on
  values are "useless for policy optimization" on their own. The actor needs the
  action-gradient, so MAGE trains the critic on action-gradient targets.
- Structural concavity:
  - NAF (Gu, Lillicrap, Sutskever, Levine; arXiv:1603.00748, Sec. 4): Q(x,u) = V(x) + A(x,u),
    A = -1/2 (u - mu(x))^T P(x) (u - mu(x)), P = L L^T. The maximiser is mu(x) in closed form.
  - PICNN (Amos, Xu, Kolter; ICML 2017; arXiv:1609.07152, abstract): networks convex in a subset
    of inputs, which allows efficient optimisation over those inputs given the others.
  - Reading: a critic that is concave in p for every context has a unique, bounded optimum and
    cannot be exploited by run-away. The price is that it cannot represent multi-modal setup
    optima. Given ~0.58 ranking accuracy, a concave (or "quadratic around a learned centre")
    p-head is a defensible low-variance option.

### 2.5 Our current design, read against the above (reading)
- Sum of per-knob-group heads (1x16 SiLU) is close to an additive model in p. Each group's
  gradient depends only on its own knobs plus context, so the model is low-capacity and
  low-variance. It cannot represent interactions except through the 2x32 trunk.
- Twin-min is about mean - 0.6*sigma (EDAC Eq. 3), which is mild. The off-support penalty is
  the right idea (COMs/NEMO family) if it is tied to the region the actor actually reaches.
- Making everything one big MLP increases representable interactions and also adversarial
  directions. The RL and MBO evidence says only do this with LayerNorm or spectral norm plus a
  conservative objective, and judge it by the Section 3 test, not by held-out accuracy.

---------------------------------------------------------------------------------------------

## 3. Optimisation-aware surrogate metrics and a concrete offline test

### 3.1 What the literature uses
- Accuracy is a poor selector. RaM (arXiv:2410.11502, Sec. 3.1, Table 1): Spearman correlation
  with final 100th-pct score was 0.161 / 0.243 / -0.116 / -0.239 / -0.573 for OOD-MSE (Ant,
  D'Kitty, Superconductor, TF-Bind-8, TF-Bind-10), against 0.257 / 0.503 / 0.101 / 0.520 /
  -0.087 for OOD-AUPCC. AUPCC is the area under the precision@k (overlap of the surrogate's
  top-k with the true top-k) vs coverage k/N curve, computed on held-out high-scoring designs
  (Def. 1). Even the better metric correlates only weakly to moderately.
- Held-out oracle protocol. Design-Bench uses oracles fitted to the full hidden data (e.g. a
  random forest for Superconductor, Spearman ~0.92) and scores 128 proposed designs (Sec. 4,
  App. B). Design-Bench also says tuning "must be performed completely offline", lists
  validation loss and rank correlation as offline criteria (App. F), and calls offline model
  selection an open problem (Sec. 8).
- Gold/proxy protocol. Gao et al. (arXiv:2210.10760, Sec. 2.1, 3): train the proxy on labels
  from a "gold" model, optimise against the proxy, track the gold score vs optimisation distance
  (sqrt KL), and fit the rise-peak-fall curve. The peak location and beta measure how
  exploitable the proxy is.
- Validation metrics for MBO: Beckham, Piche, Vazquez, Pal (arXiv:2211.10747, abstract): the
  approximate oracle is "vulnerable to adversarial examples"; they rank validation metrics by
  correlation with ground truth. The ranking itself was not on the abstract page (UNVERIFIED).
- Gradient error. MATCH-OPT Thm 3.2: the optimisation gap is bounded by max gradient error;
  Fig. 1 measures ||grad_true - grad_surrogate|| on synthetic functions. EDAC: the
  inner-product similarity of members' action-gradients is a direct, label-free quantity.
- Placebo control. Satujoda & Huggins (Vehicles 8(7):146, DOI 10.3390/vehicles8070146): a
  shuffled-setup placebo model scored lap-time MAE 0.776 s vs 0.223 s for the setup-conditioned
  model (secondary listing, see Sec. 4).

### 3.2 Proposed offline test (no simulator)
Name: cross-fit over-optimisation test (reading; assembled from Design-Bench, Gao et al.,
RaM, MATCH-OPT, EDAC).

1. Splits. GroupKFold by driver (and, as a second variant, by track) into two disjoint halves
   A and B. Repeat for K = 5 random splits and swap roles, so each architecture gets 10
   proxy/referee pairs. Group by driver so neither model can memorise a driver's own setups.
2. Proxy = the candidate architecture (1) big MLP, (2) wider heads, (3) segment model, (0)
   current. Train it on A exactly as in production, including its ensemble and penalty.
3. Referee trained on B, from deliberately different model families so exploits specific to one
   architecture do not transfer: (i) a 5-member ensemble of the current critic, (ii) a
   gradient-boosted tree model on the same features, (iii) a kNN / kernel regressor within
   (game, track). Report each referee separately and their mean. Tree and kNN referees are
   piecewise constant, so they cannot be "gradient-hacked" the same way.
4. Contexts. M ~ 500 real rows (s, z, g) from B's held-out part. Start points: (a) the row's own
   setup p0; (b) the context-median setup.
5. Optimiser. Plain gradient ascent on the proxy's production score (the same aggregate the
   actor will use: min, or mean - k*std), clipped to [-1,1], with the actor's effective step
   size. Snapshot at t in {0, 5, 10, 25, 50, 100, 200}. Variant: train a small actor on the
   proxy (gamma=0 TD3 update, same code path) and evaluate its outputs. This is closer to the
   real use.
6. Measures per snapshot, averaged over contexts:
   - claimed gain dP(t) = Q_A(p_t) - Q_A(p0);
   - referee gain dR(t) = Q_B(p_t) - Q_B(p0), in % lap-time units;
   - over-optimisation gap dP - dR;
   - distance to support: kNN distance from p_t to B-rows with the same (game, track), divided
     by the median NN distance among real rows;
   - fraction of knobs at +-1;
   - referee-ensemble std at p_t;
   - gradient agreement at real rows: cosine(grad_p Q_A, grad_p Q_B-ens), per-knob sign
     agreement, and cosine between proxy ensemble members (EDAC quantity).
7. Summaries for selection: peak referee gain max_t dR(t) and the t where it peaks (Gao-style
   rise-peak-fall); the dR vs distance curve; gap growth rate; gradient cosine.
   Primary ranking: dR at a fixed distance budget (e.g. distance <= 1.0 NN-unit), which keeps
   the referee inside the region where its own held-out accuracy is known.
8. Controls (all through the same pipeline):
   - random-direction move of the same length (dR should be about 0 or negative);
   - shuffled-setup placebo proxy (permute p within (driver, track) in A), which gives the noise
     floor of "gain";
   - best-neighbour baseline: the best real setup in A for the same (game, track, nearest
     style). The optimiser must beat a lookup of real setups.
9. Report also within-driver pair-ranking accuracy and per-context AUPCC (RaM) on B, as
   secondary columns.

Caveats (reading): the referee is trained on the same kind of confounded, noisy data, so it
shares their biases. A positive dR shows only that independent fits agree, not that the setup
is faster in simulation. Far from support the referee is extrapolating too, which is why the
distance budget and the tree/kNN referees matter. This test ranks architectures; it does not
replace the few-hundred simulator evaluations.

---------------------------------------------------------------------------------------------

## 4. Multi-task / auxiliary telemetry targets

- Satujoda & Huggins, "Staged GT3 Setup Optimization with Setup-Conditioned Telemetry Response
  Modeling in Simulation", Vehicles 8(7):146, DOI 10.3390/vehicles8070146. The MDPI page
  returned HTTP 403; I read the abstract via a citedrive.com listing. Treat details as
  secondary-source.
  - Assetto Corsa, BMW Z4 GT3, Red Bull Ring, 134 setups, fixed AI driver, 585 laps, 29,250
    segment samples. LightGBM predicts segment time plus local responses (speed, slip angle,
    tyre load spread, rake, tyre temperature, yaw response, lateral acceleration) from setup +
    segment context. GroupKFold by telemetry file.
  - Held-out lap-time reconstruction MAE: 0.223 s (Spearman 0.961) setup-conditioned segment
    model; 0.288 s setup-only; 0.687 s track-only; 0.776 s shuffled-setup placebo.
  - Setups were improved (91.430 -> 91.040 s) by a staged search in the simulator, not by
    optimising the model. From what I could read, the telemetry responses were separate
    outputs, not auxiliary losses shown to improve lap-time accuracy, and a tree model has no
    useful input-gradient.
  - Reading: this supports "segment decomposition improves held-out lap-time accuracy" with a
    fixed driver, 134 setups and one track. It says nothing about gradient quality, and the
    noise-free fixed-driver setting is the opposite of our human-driver data.
- Composite structure. Astudillo & Frazier, "Bayesian Optimization of Composite Functions"
  (ICML 2019, PMLR 97; arXiv:1906.01537, abstract): f(x) = g(h(x)) with vector-valued black-box h
  and known cheap g. Modelling h with a multi-output GP reduces simple regret "by several orders
  of magnitude" vs standard BO. "Bayesian Optimization of Function Networks" (NeurIPS 2021,
  arXiv:2112.15311, abstract): using observed intermediate outputs "substantially outperforms"
  standard BO. Reading: lap time = sum of segment times is exactly a known outer g. This is the
  strongest evidence that the segment idea helps optimisation, but it is GP/BO with active
  queries, not offline gradient ascent on an NN.
- Derivative information. Sobolev training (Czarnecki, Osindero, Jaderberg, Swirszcz, Pascanu;
  arXiv:1706.04859, abstract): training on target derivatives improves "data-efficiency and
  generalization". Telemetry is not a derivative of lap time, but per-segment targets constrain
  how the lap-time gradient decomposes.
- Negative transfer. Standley et al., "Which Tasks Should Be Learned Together in Multi-task
  Learning?" (ICML 2020, arXiv:1905.07553, abstract): one network on many tasks "often yields
  inferior overall performance" because objectives compete. Du et al., "Adapting Auxiliary
  Losses Using Gradient Similarity" (arXiv:1812.02224, abstract): weight an auxiliary loss by
  the cosine similarity of its gradient with the main-task gradient, to detect when it hurts.
- No source found that shows auxiliary physical targets improve the input-gradient quality of an
  NN surrogate used for gradient-based design. That claim is untested in the literature I found.
- Reading, specific to (3):
  - Summing ~N segment heads sums their errors. If segment errors are correlated in p (shared
    trunk), exploitation compounds across segments.
  - The aux heads offer a sanity check that is not available otherwise: a proposed p that
    "improves" lap time should also move the predicted segment speeds and min-corner speeds in
    the same direction.
  - Practical question for Ibrahim: do all ~20k rows have per-segment telemetry, or only a
    subset? If only a subset, the aux loss trains on fewer rows than the lap-time head.

---------------------------------------------------------------------------------------------

## 5. Fine-tuning a pretrained critic on a few hundred new samples

- Anchor to pretrained weights. Li, Grandvalet, Davoine (ICML 2018, arXiv:1802.01483,
  abstract): an L2 penalty toward the pretrained weights (L2-SP) is the recommended baseline
  for transfer.
- Do not distort features. Kumar, Raghunathan, Jones, Ma, Liang (ICLR 2022 oral,
  arXiv:2202.10054, abstract): full fine-tuning gives "2% higher accuracy ID but 7% lower
  accuracy OOD than linear probing". LP-FT (fit the head first, then fine-tune all layers) beats
  full fine-tuning by ~1% ID and ~10% OOD over 10 datasets.
- Residual / multi-fidelity correction. Meng & Karniadakis (J. Comput. Phys.; arXiv:1903.00104,
  abstract): a low-fidelity NN plus linear and nonlinear correction networks trained on a "very
  small set of high-fidelity data". Mapping (reading): game-data critic = low fidelity, OCD
  sim = high fidelity, learn only the correction.
- Keep old data in the batch. RLPD (arXiv:2302.02948, Sec. 4.1): "For each batch we sample 50%
  of the data from our replay buffer, and the remaining 50% from the offline data buffer". Not
  very sensitive to the ratio; 50% is the best compromise (Sec. 5.1).
- Calibrated conservatism. Cal-QL (Nakamoto et al.; NeurIPS 2023; arXiv:2303.05479, abstract):
  offline-pretrained conservative critics "tend to behave poorly during fine-tuning". A critic
  that lower-bounds the learned policy's value while upper-bounding a reference (behaviour)
  policy fine-tunes well; 9 of 11 tasks. Reading: if we use a COMs-style penalty, keep it active
  during fine-tuning. Otherwise the first sim labels can lift the penalised off-support region
  wholesale and re-open run-away directions.
- Keep the ensemble diverse. Pearce et al. (AISTATS 2020, arXiv:1810.05546, abstract):
  regularise each member toward its own draw from the prior ("anchored ensembles"), which keeps
  members apart and approximately Bayesian. Reading: fine-tuning all members on the same few
  hundred points shrinks their spread exactly where the actor operates. Use per-member
  bootstraps of the sim data plus per-member anchors.
- Refit on the optimiser's own proposals. Fannjiang & Listgarten, "Autofocused oracles"
  (NeurIPS 2020, arXiv:2006.08052, abstract): retrain the regression model as the design
  algorithm moves. Gao et al. Sec. 4.3: iterated retraining of the proxy on fresh gold labels is
  the preferred mitigation of over-optimisation. Reading: spend the sim budget in rounds (e.g.
  4 x 75): actor proposes, sim labels, critic fine-tunes, repeat. Do not do one big batch.
- Scale warning. Gao et al. Sec. 3.3: proxies trained on fewer than ~2,000 comparisons were near
  chance in their setting. A few hundred sim points cannot retrain a large critic. They can only
  correct a small head or residual.

---------------------------------------------------------------------------------------------

## Ranked recommendations (interpretation; each with its main source)

Adopt now
1. Select architectures with the cross-fit over-optimisation test (Sec. 3.2), not with held-out
   accuracy alone. Primary metric: referee-scored gain at a fixed distance-to-support budget.
   Secondary: within-driver ranking accuracy and gradient agreement.
   [Design-Bench arXiv:2202.08450 Sec. 4/8; Gao et al. arXiv:2210.10760 Sec. 2-3; RaM
   arXiv:2410.11502 Table 1]
2. Pessimism with an explicit knob. Replace twin-min (about mean - 0.6 sigma) with an ensemble of
   5-10 members on driver-grouped bootstraps, scored as mean - k*std, and tune k with test 1.
   [EDAC arXiv:2110.01548 Eq. 3, Fig. 2b; Coste et al. arXiv:2310.02743; Design-Bench Table 2
   Grad. Min/Mean]
3. Anchor the actor to real setups: TD3+BC actor loss lambda*Q(c, pi(c)) - ||pi(c) - p_data||^2,
   lambda = alpha / mean|Q|, start alpha = 2.5 (D4RL value; alpha 2-3 similar, 1 or 4 worse on
   some tasks), z-score inputs. Cap the actor's distance from support at the budget where test 1
   peaks. [Fujimoto & Gu, arXiv:2106.06860, Eq. 3/5, Sec. 5]
4. If any critic gets bigger than the current heads, give it LayerNorm (per-sample, not
   BatchNorm) or spectral norm on hidden layers, keep SiLU, and do not scale the actor.
   [RLPD arXiv:2302.02948 Sec. 4.2; BRO arXiv:2405.16158 Fig. 5, App. B.3, Sec. 2.2; Bjorck et
   al. arXiv:2106.01151 Table 1]

Test next (in this order)
5. COMs-style conservative term: negatives = T gradient-ascent steps from data on the current
   critic; push their Q down under a dual constraint gap <= tau (tau = 0.5 in z-scored q). Use
   the same T and step size as the actor's effective reach. [COMs arXiv:2107.06882 Eq. 3-6,
   Table 3]
6. Ranking loss within (driver, track): pairwise or listwise on setups, alongside or instead of
   MSE. This removes the driver-skill offset that dominates MSE. [RaM arXiv:2410.11502;
   Tri-mentoring arXiv:2309.11592]
7. Gradient regularisers on dQ/dp: EDAC member-gradient diversity, an input-gradient-norm or
   sharpness penalty, Gaussian noise on p. [EDAC Sec. 4; RoMA arXiv:2110.14188 Sec. 2;
   IGNITE arXiv:2503.04242; TD3 Sec. 5.3]
8. A concave-in-p head (NAF-style quadratic around a learned context-dependent centre, or a
   PICNN) as a low-variance baseline in test 1. [NAF arXiv:1603.00748 Sec. 4; PICNN
   arXiv:1609.07152; PAVE arXiv:2601.22970 Eq. 15]
9. Segment-response multi-task model: run it through test 1 with its lap-time head. Check
   aux/main gradient cosine and drop aux heads that conflict. Use segment/telemetry predictions
   as a plausibility check on actor proposals. Evidence for accuracy gains exists (fixed
   driver, LightGBM); evidence for gradient-quality gains does not. [Satujoda & Huggins,
   Vehicles 8(7):146; Astudillo & Frazier arXiv:1906.01537; Du et al. arXiv:1812.02224;
   Standley et al. arXiv:1905.07553]
10. Sim fine-tuning protocol: freeze the trunk and fit a small residual head first (LP), then
    optional L2-SP-anchored full fine-tune. Use 50/50 batches of game data and sim data, keep the
    conservative term on, use per-member bootstraps and anchors, and spend the budget in 3-4
    rounds of actor proposals. [Kumar et al. arXiv:2202.10054; Li et al. arXiv:1802.01483;
    Meng & Karniadakis arXiv:1903.00104; RLPD Sec. 4.1; Cal-QL arXiv:2303.05479; Fannjiang &
    Listgarten arXiv:2006.08052; Gao et al. Sec. 4.3]

UNVERIFIED items in this file: RaM Table 3 numbers; REDQ N/M values; MOPO penalty form; ReBRAC
ablation specifics; Beckham et al. metric ranking; full method details of Satujoda & Huggins
(secondary listing only); venues of TD3, Gao et al., Xu et al. and PAVE (not shown on the pages I
opened).
