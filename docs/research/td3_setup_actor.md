# Setup agent actor: TD3 at gamma = 0 against a frozen, offline-trained critic

Date: 2026-11-22. Author: web research for the setup-agent actor stage.
Companion to `critic_for_td3_actor.md` (same folder), which covers offline MBO exploitation,
critic pessimism, critic size/normalisation, gradient penalties, the cross-fit referee test and
critic fine-tuning. Those topics are referenced, not repeated, here ("critic file, Sec. x").

Conventions: "Source says" = quoted or paraphrased from the source I opened (section / table /
equation given). "Reading" = my interpretation. "Abstract only" = I opened only the abstract page.
UNVERIFIED = I could not open the primary source or could not find the detail on the page I opened.
"Search summary" = a detail that came only from a search-engine summary, not the source itself.

Notation: context c = (s~, z, g); action p in R^15 (normalised knobs); frozen critic returns
(q1, q2) with q = -J (J = % lap-time gap to the track median); actor pi(c); dataset pairs (c_i, a_i).

---------------------------------------------------------------------------------------------

## 1. TD3 machinery at gamma = 0 with a frozen critic

### 1.1 Source says

Amos, "Tutorial on amortized optimization" (arXiv:2202.00665v5, 5 Oct 2025; venue not stated on
the arXiv HTML page I read; full text opened via arXiv HTML).
- Actor = amortised max-Q. Sec. 3.6.3: many model-free actor-critic methods for continuous
  spaces are "objective-based amortization of the max-Q operation in eq. 3.37"; the policy
  improvement step is argmax_theta E_{x~p(x)} Q(x, pi_theta(x)) (Eq. 3.47), summarised as
  A_DPG = (-Q, U, X, p(x), pi_theta, L_obj) (Eq. 3.48). Named instances: DPG, DDPG, TD3.
- Regression- vs objective-based amortisation (Sec. 2.2.1).
  - Regression (Eq. 2.9) fits a model to known solutions y*(x). "Regression-based learning works
    the best for distilling known solutions into a faster model." Cons: y*(x) "may be expensive
    to compute"; "May be hard when y*(x) is not unique." The l2 regression loss "ignores the
    objective values", so two predictions with very different objective values can get the same
    loss.
  - Objective-based (Eq. 2.10-2.11) minimises the objective f(pi(x), x) directly. "Objective-based
    methods thrive when the gradient information is informative." Cons: "Can get stuck in local
    optima of f(y,x)", "Often requires computing grad_y f(y,x)". Pros: "does not require y*(x)",
    "Easily learns non-unique y*(x)".
  - Remark 2: objective-based amortisation "works best when a gradient-based optimizer is able to
    successfully solve" the problem from scratch.
- Fully vs semi-amortised (Sec. 2.1.1-2.1.2). A fully-amortised model "does not access the
  objective f" at inference and works best when "the solution mappings y*(x) are predictable"
  and the context domain is relatively small. Semi-amortised models access f (e.g. unrolled
  gradient steps). "When fully-amortized models don't work well, semi-amortized models help open
  up the black box." Warm-starting a solver from the amortised output differs in that
  "warm-starting and fine-tuning only learns the initial prediction".
- Amortisation gap. Sec. 3.1.1 / 4.1.1 define it (after Cremer et al. 2018) as the difference
  between the amortised prediction and the solution obtained by solving each instance directly.
  Sec. 5.5 lists "Understanding the amortization gap" as open.
- Surrogate exploitation. Sec. 4.1.2: because Q is a neural network "susceptible to adversarial
  examples", directly optimising it "may result in a deceptively good policy". Sec. 3.6.9: a
  stronger policy optimiser exploits optimistic value errors more, worse for semi-amortised /
  iterative policies.
- When amortisation loses (Ch. 5). Fully-amortised policies "solve the optimization problems in
  constant time" and can beat classical solvers within the training context distribution, but
  "can deeply struggle to generalize". Recommended practice: flag poorly solved instances with a
  cheap residual check and re-solve them with a standard solver (Sec. 5.2); keep a slower
  optimiser as fallback for out-of-distribution contexts (Sec. 5.5 item 6). Amortisation "does
  not magically solve otherwise intractable optimization problems".

Marino, Piche, Ialongo, Yue, "Iterative Amortized Policy Optimization" (NeurIPS 2021,
arXiv:2010.10670; full text via ar5iv).
- Measured the amortisation gap of the direct (fully amortised) SAC policy: 100 Adam steps,
  lr 5e-3, starting from the network output, on 100 on-policy states (Sec. 4.2.4, App. A.3).
  The gaps are "small relative to the objective" and play a "negligible role in evaluation
  performance"; test-time gradient optimisation of the direct policy gave no noticeable change
  (Fig. 20). No single numeric gap value is given in the text.
- Exploitation (Sec. 3.3): "More flexible policy optimizers exacerbate the problem, exploiting
  this uncertainty to a greater degree." They view min(Q1,Q2) as mu_Q - beta*sigma_Q with beta = 1
  (after Ciosek et al.) and had to raise beta to 1.5 (Hopper) / 2.5 (others) for the iterative
  optimiser; for the direct actor raising beta did not help, so it stayed at 1 (App. A.4, Fig. 3).

Brandfonbrener, Whitney, Ranganath, Bruna, "Offline RL Without Off-Policy Evaluation"
(NeurIPS 2021, arXiv:2106.08909; full text via ar5iv). The closest published analogue to
"frozen critic + one actor-extraction step".
- One step of regularised policy improvement on an on-policy estimate Q^beta of the behaviour
  policy: "all of the one-step algorithms usually outperform the best iterative algorithms
  tested" on D4RL (Sec. 5, Table 1), and the method is "more robust to hyperparameters".
- Reason (Sec. 6.3): iterative methods suffer iterative error exploitation: the policy picks
  over-estimated actions and dynamic programming propagates the bias; the one-step algorithm "is
  robust to errors". One-step loses on random (poor-behaviour) data (halfcheetah-random 6.9 vs
  35.4), and multi-step helps when there is "sufficient coverage to reduce the magnitude of the
  noise" (Sec. 7).
- Operators compared (Sec. 4.3): reverse-KL regularisation (Eq. 3) max E_pi[Q] - alpha*KL(pi||beta_hat),
  alpha in {0.03, 0.1, 0.3, 1, 3, 10}; exponentially weighted imitation (Eq. 4), tau in
  {0.1, ..., 30}, weights clipped at 100; "Easy BCQ" (Eq. 2): argmax-Q among M behaviour samples,
  M in {2, ..., 100}. No operator wins everywhere; reverse KL is the most consistent (e.g.
  hopper-medium 83.3 vs 58.8 prior best; but hopper-medium-replay 71.0 vs exp-weight 94.1).
  Networks 2 x 1024 ReLU, Adam 1e-4, batch 512, policy 100k steps (App. C.1). Hyperparameters were
  tuned with environment access ("a small (< 10) set", Sec. 2).

Park, Frans, Levine, Kumar, "Is Value Learning Really the Main Bottleneck in Offline RL?"
(arXiv:2406.09329v2, Oct 2024; venue not shown on the page I read).
- Test-time policy improvement "OPEX" (Sec. 6.4, Eq. 11): a <- a + beta * grad_a Q(s, a) at
  evaluation, "a single line of additional code"; and test-time training of the actor on
  evaluation states with Q frozen (Eq. 12). Both improve over the base policy on many tasks
  (Fig. 8; no exact numbers in text). Main extraction result in Sec. 2.3 below.

Jain, Kosaka, Li, Kim, Biyik, Lim, "Mitigating Suboptimality of Deterministic Policy Gradients
in Complex Q-functions" (arXiv:2410.11833v2, Oct 2025 version; venue not stated on page).
- Abstract: when "the Q-function exhibits many local optima", DPG's gradient ascent is "prone to
  getting stuck". Remedy (SAVO) in Sec. 4 below.

Contextual-bandit DPG. I found no paper that studies DPG with a frozen critic for
continuous-action contextual bandits as such. Kallus & Uehara, "Doubly Robust Off-Policy Value and
Gradient Estimation for Deterministic Policies" (NeurIPS 2020, arXiv:2006.03900, abstract only)
estimates "policy value and gradient of a deterministic policy from off-policy data when actions
are continuous"; whether the paper treats the one-step (bandit) case explicitly is not on the
abstract (a search summary of the NeurIPS reviews says it covers H = 1; UNVERIFIED). Silver et
al., "Deterministic Policy Gradient Algorithms" (ICML 2014) is the foundation (not re-opened).

### 1.2 Reading: which TD3 components still matter

With gamma = 0 the TD3 target is y = r (no bootstrap), and with the critic frozen there are no
critic updates at all.

| TD3 component | Purpose in TD3 | Status at gamma = 0, frozen critic |
|---|---|---|
| Critic target network (tau) | Stable bootstrap target | Irrelevant: no bootstrap, no critic update. |
| Actor target network | Produces a' for the critic target | Irrelevant: only used inside the target. |
| Target policy smoothing (sigma 0.2, clip 0.5) | Regularise Q over nearby actions in the target | Irrelevant as written (it acts on critic training). Its gamma = 0 analogue is input noise on p when training the critic (critic file, Sec. 2.4). An actor-side analogue, maximising E_eps Q(c, pi(c)+eps), smooths the objective; I found no source testing it for actor extraction. |
| Delayed policy update (d = 2) | Let the critic settle before the actor moves | Irrelevant: the critic is settled. d only rescales the actor's effective learning rate. |
| Twin critics / clipped double-Q | Fight over-estimation in the target | Still relevant, but only as the score the actor maximises (Q1, min, mean - k*std). See Sec. 5. |
| Exploration noise | Online data collection | Irrelevant offline. Returns in the sim fine-tune stage (Sec. 6). |
| Deterministic actor, tanh output | Policy class | Still relevant (Sec. 3, 4). |

So the stage reduces to: minimise over actor weights E_{c~D}[ -score(c, pi(c)) + regulariser ].
That is objective-based, fully-amortised optimisation in Amos's taxonomy, and exactly
Brandfonbrener et al.'s one-step setting. At gamma = 0 it is even cleaner: Q(c, p) = E[r | c, p]
does not depend on the policy, so the dynamic-programming error propagation that one-step avoids
cannot occur. The only remaining failure mode is the actor exploiting the critic's errors at
off-support p (critic file, Sec. 1), which is why Sec. 2 (support regularisation) and Sec. 5
(pessimistic score) carry the weight. Calling the stage "TD3" is fine for the thesis narrative,
but the update that actually runs is a regularised deterministic policy gradient.

What the amortised actor buys over per-context optimisation (reading):
- Compute is not the argument. Per-context gradient ascent over 15 inputs of a small MLP takes
  milliseconds, so Amos's main argument (speed) is weak here.
- Real benefits: (a) one network shares structure across hundreds of (game, track, driver)
  contexts, an implicit smoothness regulariser in c; (b) one-pass output for unseen contexts at
  deployment, which the thesis formulation requires; (c) it is the object that later receives
  online fine-tuning.
- Real cost: an amortisation gap (actor worse than per-context ascent on the same objective), and
  "struggle to generalize" to contexts unlike the training ones (Amos Ch. 5). Marino et al.
  found the gap negligible for SAC on MuJoCo; our contexts are fewer and more heterogeneous, so
  measure it (Sec. 7) instead of assuming it.
- Practical consequence: keep a per-context solver (gradient ascent on the same regularised
  objective, warm-started from pi(c)) as reference and fallback, as Amos Sec. 5.2 recommends.
  Park et al.'s OPEX is the same idea at test time, but unregularised OPEX on our critic is plain
  gradient ascent, which the critic file (Sec. 1.2) shows is exploitable. Keep the anchor term in
  any refinement.

---------------------------------------------------------------------------------------------

## 2. Keeping the actor on the data support

### 2.1 TD3+BC (Fujimoto & Gu, NeurIPS 2021, arXiv:2106.06860; full PDF read)

Source says:
- Actor objective (Sec. 5, Eq. 3):
  pi = argmax_pi E_{(s,a)~D}[ lambda * Q(s, pi(s)) - (pi(s) - a)^2 ].
- State normalisation (Eq. 4): s_i = (s_i - mu_i) / (sigma_i + eps), eps = 1e-3, statistics over
  the whole dataset.
- Q scaling (Eq. 5): lambda = alpha / ((1/N) * sum_{(s_i,a_i)} |Q(s_i, a_i)|). "In practice, we
  estimate this mean term over mini-batches"; it "is not differentiated over, and is simply used
  to scale the loss". alpha = 2.5. Motivation: "If we assume an action range of [-1, 1], the BC
  term is at most 4, however the range of Q will be a function of the scale of the reward."
- Hyperparameters (Table 4): TD3 defaults unchanged. Adam, actor and critic lr 3e-4, batch 256,
  discount 0.99, tau 5e-3, policy noise 0.2, clip (-0.5, 0.5), policy frequency 2; actor and
  critic 2 x 256 ReLU; 1M steps (Sec. 6). alpha was the only tuned value, from (1, 2, 2.5, 3, 4),
  on Hopper-medium and Hopper-expert with one seed (App. B).
- Ablations (Sec. 6, Fig. 5): BC alone and TD3 alone are both much worse; removing state
  normalisation "has the least significant impact, but it still provides some benefit"; TD3+BC
  "never underperforms vanilla behavior cloning, even on the expert tasks".
- alpha sensitivity (Fig. 6): "effectively no performance difference between alpha = 2 and
  alpha = 3"; performance "begins to degrade on select tasks" at alpha = 1 (more imitation) and
  alpha = 4 (more RL).
- Tuning heuristic (App. B): "if we see divergence in the value function due to extrapolation
  error, then we need to decrease lambda"; if "the performance resembles the performance of the
  behavior agent, then higher values of lambda should be considered".
- D4RL total (Table 2): TD3+BC 979.3 +- 33.4, Fisher-BRC 974.6, CQL 764.3, BC 595.3.
- All offline policies showed high episode-to-episode and checkpoint-to-checkpoint variance
  (Sec. 4, Figs. 2-3), TD3+BC included.

Source says (official code, github.com/sfujim/TD3_BC, file TD3_BC.py, main branch, read
2026-11-22; commit hash not recorded): `Q = self.critic.Q1(state, pi)`;
`lmbda = self.alpha/Q.abs().mean().detach()`; `actor_loss = -lmbda * Q.mean() + F.mse_loss(pi, action)`.
Actor 256-256 ReLU, output `max_action * tanh`.

Reading, important for transfer:
- The code normalises by mean |Q(s, pi(s))| over the batch, not mean |Q(s_i, a_i)| as in Eq. 5.
- `F.mse_loss` averages over batch and action dimensions, so the code's BC term is the per-knob
  mean squared error: Eq. 3's squared norm divided by action_dim (6 or 8 in D4RL locomotion; 15
  for us). alpha = 2.5 was tuned with this convention, so keep the per-dimension mean if we
  start from alpha = 2.5.
- Our q = -J, a % gap to the track median, so Q is roughly centred at 0. mean|Q| then measures
  where the median sits, not how steep Q is in p. lambda = alpha/mean|Q| can be large and
  batch-dependent. Eq. 5's intent is to balance the Q-gradient against the BC gradient. With a
  centred target, a scale that ignores the offset keeps that intent, e.g. the batch std of the
  score, or a fixed lambda set from the typical |grad_p score| on data. No source I opened tests
  this; it follows from the Eq. 5 motivation.

### 2.2 ReBRAC (Tarasov, Kurenkov, Nikulin, Kolesnikov, NeurIPS 2023, arXiv:2305.09836; full PDF)

Source says:
- Design choices added to TD3+BC (Sec. 3, Table 1): deeper networks (3 hidden layers, actor and
  critic); LayerNorm "between each layer of the critic networks" (not the actor); larger batch
  (1024 on Gym-MuJoCo); decoupled actor and critic penalties; discount 0.999 on AntMaze. State
  normalisation was dropped ("typically results in negligible impact").
- Actor (Eq. 3): pi = argmax E_{(s,a)~D}[ Q(s, pi(s)) - beta1 * (pi(s) - a)^2 ]; critic (Eq. 4)
  subtracts beta2 * (a' - a_hat')^2 inside the target. Q normalised as in TD3+BC (Sec. 3).
- Hyperparameters (App. B, Table 10): Adam; batch 1024 Gym-MuJoCo / 256 other; lr 1e-3
  Gym-MuJoCo, 3e-4 Adroit and V-D4RL, 1e-4 AntMaze, all networks; tau 5e-3; 3 x 256 ReLU, all
  networks. Chosen beta1 (Table 11) mostly 0.001-0.1 on D4RL, up to 1.0 on V-D4RL; beta2 0-0.5.
  Tuned on 4 seeds, reported on 10 unseen seeds.
- Ablation (Table 8; "All" = mean normalised score over domains):

  | Removed / changed | Gym-MuJoCo | AntMaze | Adroit | All |
  |---|---|---|---|---|
  | ReBRAC (full) | 80.6 | 75.3 | 58.0 | 72.2 |
  | w/o actor penalty | 22.8 | 0.1 | 0.0 | 11.4 (-84.2%) |
  | w/o LayerNorm (critic) | 59.2 | 0.0 | 25.1 | 38.0 (-47.3%) |
  | w/o extra layer | 78.5 | 18.1 | 59.0 | 61.9 (-14.2%) |
  | w/o large batch | 75.9 | - | - | - |
  | w/o critic penalty | 81.1 | 72.2 | 56.9 | 71.5 (-0.9%) |
  | w/o decoupling | 79.8 | 76.9 | 56.7 | 71.6 (-0.8%) |
  | TD3+BC, tuned | 71.8 | 27.9 | 53.5 | 58.3 |

  "The algorithm fails to learn most tasks when the actor penalty is disabled"; "the critic
  penalty plays a minor role". Single changes added to TD3+BC alone were not enough (e.g. TD3+BC
  with large batch only: 7.9 All).
- Depth (Sec. 4.5, Fig. 2, AntMaze): "On average, four critic layers and three actor layers were
  the best"; "decreasing the critic's size leads to the worst performance"; "Changing only the
  actor's network is more stable on average."
- Offline-to-online (Sec. 4.3, Tables 6-7): critic penalty disabled, actor penalty linearly
  decayed to half its initial value, no extra tuning. Total average 55.0 -> 91.1 (Cal-QL
  31.52 -> 58.08, IQL 42.45 -> 65.10, TD3+BC 36.7 -> 45.4). Cumulative regret 0.18 (Cal-QL 0.44).
- Expected Online Performance (Sec. 4.6, Table 9; after Kurenkov & Kolesnikov 2022): best
  expected score if k hyperparameter settings can be tried online. ReBRAC Gym-MuJoCo 62.0 (1
  policy), 70.6 (2), 73.3 (3), 74.8 (5), 75.6 (10), 76.0 (20).

Reading: critic-side ReBRAC choices (LayerNorm, depth, critic penalty, discount) belong to the
critic stage, which is frozen now. The actor-side lesson is clear: the actor penalty is the most
important single component (removing it cost 84% on average), and actor depth matters less than
critic depth.

### 2.3 Alternatives

BRAC (Wu, Tucker, Nachum, arXiv:1911.11361; full text via ar5iv).
- Value penalty (divergence inside the Q target, Eq. 5-6) vs policy regularisation (divergence
  only in the actor update, Eq. 7): value penalty "usually slightly better" (Sec. 4.3). No
  divergence (MMD, KL primal, KL dual, Wasserstein) was consistently better or worse (Sec. 4.4).
  A fixed alpha "performs better than adaptive training"; BEAR's learned alpha kept increasing
  (Sec. 4.1). A k = 2 Q-ensemble with min was enough; k = 1 "sometimes fails" (Sec. 4.2).
  Conclusion: "many of the technical complexities introduced in recent methods are unnecessary".
- Reading: at gamma = 0 a value penalty is multiplied by gamma and vanishes, so policy-constraint
  vs value-penalty is not a choice we have. BEAR's MMD constraint (Kumar et al. 2019,
  arXiv:1906.00949, not opened) is one more divergence; BRAC found no divergence better than
  another.

SPOT (Wu, Wu, Qiu, Wang, Long, "Supported Policy Optimization for Offline Reinforcement
Learning", arXiv:2202.06239; code github.com/thuml/SPOT; full text via ar5iv; venue not stated on
the arXiv page).
- Actor (Eq. 9): minimise E_s[ -Q(s, pi(s)) - lambda * log pi_beta_hat(pi(s)|s) ], behaviour
  density from a conditional VAE (negative ELBO as log-density, L = 1). Q term divided by mean |Q|
  as in TD3+BC. lambda tuned from {0.05, 0.1, 0.2, 0.5, 1.0, 2.0} on Gym (App. C.1).
- Argument: divergence penalties "may mismatch the inherent density-based definition of support
  set"; SPOT constrains support directly, so the actor may move anywhere the data has density
  rather than toward the behaviour mean.
- Results (SPOT's own runs): Gym-MuJoCo total 773.0 vs TD3+BC 677.4 (Table 2); AntMaze total
  359.6 vs 120.2 (Table 3).

PRDC (Ran, Li, Zhang, Zhang, Yu; ICML 2023; arXiv:2306.06569; abstract only). "searches the
entire dataset for the nearest state-action sample and then restricts the policy with the action
of this sample". Claimed less conservative than distribution/support constraints when the
behaviour is suboptimal. Numbers not extracted.

Advantage-weighted extraction (AWR / AWAC / IQL).
- IQL (Kostrikov, Nair, Levine, arXiv:2110.06169; full text via ar5iv): policy via Eq. 7,
  max E[exp(beta (Q(s,a) - V(s))) log pi(a|s)] on dataset actions only; "never needs to evaluate
  actions outside of the dataset". beta = 3 (locomotion), 10 (AntMaze), 0.5 (Kitchen/Adroit);
  expectile tau 0.7 / 0.9; weights clipped at 100; 2 x 256 ReLU, Adam 3e-4. AWAC (Nair et al.,
  arXiv:2006.09359) uses the same extraction rule; not opened.
- Park et al. (arXiv:2406.09329, Sec. 5, Table 1): with the same value function, "DDPG+BC is
  better than or as good as AWR in 15 out of 16 settings" (e.g. exorl-walker 193 vs 94). Reasons
  (Sec. 5.4): AWR's actions "always lie within the convex hull of dataset actions"; it lacks
  DDPG+BC's "mode-seeking" first-order value term; few high-advantage samples dominate and it
  overfits (Fig. 4); under limited coverage it can revert toward unweighted BC. DDPG+BC alpha
  grids varied widely by domain ({1, 3, 10, 30} on D4RL hopper/walker; App. C.6.1, Table 3).

%BC / filtered BC (Chen et al., "Decision Transformer", arXiv:2106.01345, Sec. 5.1, Table 3; ar5iv).
"run behavior cloning on only the top X% of timesteps in the dataset, ordered by episode
returns". D4RL averages: 10%BC 56.7, 25%BC 52.7, 40%BC 49.4, 100%BC 39.5 (DT 56.1, CQL 43.5).
Caveats: "in low data regimes ... %BC is weak"; choosing X needs rollouts, so as a method %BC is
"not a realistic approach" (it remains a strong baseline). (Venue not on the page I read.)

### 2.4 Reading: what is cleanest for us, and what the BC anchor should be

Our setting: frozen supervised critic, gamma = 0, every context has many real setups (order of
hundreds per (game, track), fewer per (driver, track)), many of them bad, confounded labels.

1. Objective form. TD3+BC / DDPG+BC style (critic gradient + anchor) is the cleanest. Park et al.
   found it the best extractor from a fixed value function; it is ReBRAC's backbone; with a
   frozen critic it is one loss line. AWR / IQL-style extraction cannot leave the convex hull of
   the data (Park et al. Sec. 5.4), so at best it re-weights real setups. That is a useful
   baseline (Sec. 7) but cannot show what the critic adds beyond the data.
2. The anchor target. Plain TD3+BC anchors to every dataset setup of the context with equal
   weight, so the minimiser of the BC term is the context mean of all setups. The mean of two
   different good setups is not itself a real setup (Sec. 4), and with many bad setups the mean
   is mediocre. Options, cheapest first:
   - (a) Filtered anchor ("%BC anchor"): BC only toward setups in the top X% by critic score
     within the context (e.g. per (game, track, style bin)). DT Table 3: X = 10% was best when data
     is plentiful, weak in low-data regimes, so pick X so that each context keeps at least a
     handful of setups. Rank by the critic (which conditions on s~), not by the raw label, which
     mostly ranks drivers.
   - (b) Advantage-weighted anchor: weight each BC term by w_i = exp(beta * (score(c, a_i) - V(c)))
     with V(c) the mean or an upper expectile of the score over the context's setups, clipped at
     100 (IQL / one-step conventions). A soft version of (a). Park et al.: a few high-weight
     samples dominate, so clip and use a moderate beta.
   - (c) Nearest-neighbour anchor (PRDC idea): (pi(c) - a_NN)^2, a_NN = the (filtered) dataset
     setup of the context nearest to pi(c). Does not pull toward a mean, so it tolerates
     multi-modal data. The target switches as pi moves. Abstract-only evidence.
   - (d) Density anchor (SPOT): a CVAE or flow on p given c; penalise -log density. Most
     principled support constraint; costs a second model.
   Start with (a) or (b) inside the TD3+BC loss, test (c) as a cheap variant, keep (d) for the
   case where (a)-(c) fail the offline test.
3. Strength. One fixed weight (BRAC: fixed better than adaptive), chosen by the cross-fit referee
   test (critic file, Sec. 3.2) at a fixed distance-to-support budget, not by the critic's own
   score. Report the sweep as a curve (Gao et al.'s rise-peak-fall, critic file Sec. 1.3).

---------------------------------------------------------------------------------------------

## 3. Actor architecture for a contextual optimiser

### 3.1 Source says

- Sizes used by the reference methods. TD3 code 256-256 ReLU, `max_action * tanh`; TD3+BC same,
  lr 3e-4, batch 256 (Table 4); ReBRAC 3 x 256 ReLU actor, no LayerNorm in the actor, lr 1e-3 /
  3e-4 / 1e-4 by domain, batch 1024 / 256 (Table 10); Diffusion-QL 3 x 256 Mish (App. B);
  Brandfonbrener one-step 2 x 1024 (App. C.1).
- Scaling the actor does not help. SimBa (Lee et al., arXiv:2410.09754v2, May 2025; venue not
  shown on the page I read): default actor = 1 residual block, width 128; critic = 2 blocks, width
  512; lr 1e-4 (Table 7). Scaling the actor's width or depth "tends to reduce performance"
  (Sec. 7.2, Fig. 13); the authors suggest the actor's target is simpler. SimBa's components (input
  RSNorm, pre-LN residual block, post-LN) are applied to actor and critic; "removing any key
  component significantly impacts SimBa's performance" (App. C.1). BRO (arXiv:2405.16158): "we
  did not find benefits from scaling the actor networks" (critic file, Sec. 2.2). ReBRAC: three
  actor layers best on average; actor-only changes "more stable" (Sec. 4.5).
- Input normalisation. TD3+BC Eq. 4 (z-score, eps 1e-3): small but positive effect; ReBRAC
  dropped it ("negligible impact"); SimBa uses running-statistics normalisation (RSNorm).
- Output into a box. TD3 / TD3+BC: tanh scaled by max_action. Park et al. (App. C): for DDPG+BC
  they "clip actions to [-1, 1] in the deterministic gradient term" and found this better than
  tanh squashing (their policy is a Gaussian with fixed std 1; deterministic term uses the mean).
- Conditioning. FiLM (Perez, Strub, de Vries, Dumoulin, Courville; AAAI 2018; arXiv:1709.07871;
  abstract only): "feature-wise affine transformation based on conditioning information". SAVO
  uses a deep-set summariser plus FiLM to condition successive actors on earlier actions (Sec.
  4.2.3). I found no study comparing concatenation vs FiLM for small context vectors in RL actors.
- Output constraints. Kasaura, Miura, Kozuno, Yonetani, Hoshino, Hosoe, "Benchmarking Actor-Critic
  Deep RL Algorithms for Robotics Control with Action Constraints" (IEEE RA-L 8(8):4449-4456,
  2023; arXiv:2304.08743; full text via ar5iv). Compared 13 variants on TD3 and SAC: closest-point
  projection (DPro, critic on projected actions; DPre, critic on pre-projected actions), "+"
  versions with a violation penalty, differentiable optimisation layers (DOpt, cvxpylayers),
  Neural Frank-Wolfe (NFW), alpha-projection (DAlpha), radial squashing (DRad). Findings: DPro
  performed poorly and "pre-projected actions should be used for training the critic" (Sec.
  IV-E.1); "The use of optimization layers and NFWPO comes with significant runtime overheads"
  and DOpt did not clearly beat DPre+, DAlpha or DRad (IV-E.2); "Mapping techniques are useful
  alternatives to optimization layers" (IV-E.3); penalty terms help against the zero-gradient
  issue of projection. Box constraints are handled by tanh (Sec. II-A).

### 3.2 Reading for our dimensions (inputs ~25-35, output 15)

- Size. The actor only has to represent the map c -> argmax_p score. With a few hundred distinct
  training contexts, a large actor can memorise per-context critic quirks, which hurts unseen
  contexts. Start at TD3+BC's 2 x 256 ReLU (or SimBa-scale 128); 3 x 256 as a variant. Do not
  scale the actor (SimBa, BRO, ReBRAC all point the same way).
- LayerNorm in the actor: not needed (ReBRAC has none; TD3+BC has none). Harmless if inputs are
  z-scored; not a priority.
- Inputs. z-score the continuous parts of s~ and z with dataset statistics (eps 1e-3, TD3+BC
  Eq. 4). Leave the one-hot g unscaled.
- Deployment with g = uniform: this input is never seen in training if training uses one-hots,
  so the actor's output there is an untrained interpolation. The critic has the same problem.
  If "g uniform" means "good on average over games", train the actor on that meaning explicitly:
  for a share of each batch, feed g = uniform to the actor and score its output with the mean of
  the critic over the five one-hot g values, i.e. (1/5) sum_k score(s~, z, e_k, pi(s~, z, u)).
  This is my reading; it is a formulation question for the architect and Ibrahim, not a settled
  practice from a source.
- Concat vs FiLM. With a 5-dim one-hot and ~20 continuous dims, concatenation into the first
  layer is the default and gives each game its own bias. FiLM (per-game scale and shift of hidden
  units) or per-game output heads are the next step if per-game behaviour differs strongly. No
  evidence either way at this size; low priority.
- Box output. tanh scaled to the per-knob normalised bounds of the critic's training domain (the
  TD3 default). Check how many dataset setups sit exactly at a bound. Game setups often use end
  clicks. If many do, tanh needs very large pre-activations to reach them and its gradient
  vanishes there. Then use a slightly wider tanh range followed by a clip, or a linear output
  with clip plus a small out-of-box penalty (Park et al.'s clip evidence). Sigmoid is tanh
  rescaled and changes nothing.
- Discrete clicks. Game knobs are discrete. Score the rounded setup when evaluating, since the
  critic was trained on discrete values and may behave differently between clicks.
- Extra inequality constraint, in order of preference:
  1. Reparameterise so the constraint holds by construction when it is simple, e.g. for
     p_a <= p_b output p_a and a non-negative slack via softplus; for a sum bound output a
     sigmoid fraction of the remaining room.
  2. Closed-form projection at the output (half-space or box-plus-half-space), plus a penalty on
     the pre-projection violation so the projection is rarely active (Kasaura et al.'s "+"
     variants address the projection's zero-gradient issue). Evaluate the critic on the
     projected, feasible setup: the critic was trained on real feasible setups, so the DPre
     option ("critic on pre-projected actions") does not apply to a frozen critic.
  3. alpha-projection / radial squashing if the feasible set is convex with a known interior
     point (cheap mappings, matched optimisation layers in Kasaura et al.).
  4. Differentiable optimisation layers: avoid; runtime cost with no clear gain (Kasaura et al.).

---------------------------------------------------------------------------------------------

## 4. Multi-modality

### 4.1 Source says

- Diffusion-QL (Wang, Hunt, Zhou; ICLR 2023; arXiv:2208.06193; full text via ar5iv). 2-D bandit
  with four Gaussian modes (Sec. 4, Fig. 1): "TD3+BC cannot converge to the optimal mode since the
  behavior policy places most density" elsewhere; BC-MLE "is limited to a single mode"; BCQ places
  actions on the four corners; BEAR-MMD places actions randomly; Diffusion-QL "successfully
  converges to the optimal bottom corner". Actor loss (Eq. 3): diffusion BC loss minus
  alpha * E[Q], alpha = eta / E|Q| (not differentiated), eta = 1.0 on Gym. N = 5 diffusion steps
  on D4RL; 3 x 256 Mish; "four to five times slower in action inference" than a feed-forward
  policy (App. G). The final sample is the action; no test-time best-of-K selection. D4RL Gym
  average 88.0 vs TD3+BC 75.3; AntMaze 69.6 vs 27.3 (Table 1).
- Amos (Sec. 2.2.1, 5.4): regression-based amortisation "can fail ... if there are many possible
  ground-truth solutions for a context"; objective-based losses handle non-unique solutions more
  easily. Regression can instead fit "a probabilistic model that predicts a distribution of
  possible candidate solutions" (Remark 1).
- SAVO (arXiv:2410.11833v2): k successive actors; actor i is trained on the surrogate
  max{Q(s,a), max_{j<i} Q(s,a_j)} that flattens regions earlier actors cover (Sec. 4.2.1, Eq. 7),
  and the agent acts with argmax Q over the k+1 proposals (Eq. 5). Baselines included a 3-actor
  ensemble, CEM search and sampling (Wolpertinger); SAVO "consistently outperforms" them
  (performance profiles; no baseline numbers in text). Main runs use 3 actors; "10 actors are
  mostly enough" (Sec. 6.4). Cost (Table 1): GPU memory 619 MB (TD3) -> 640 MB (k = 3) -> 681 MB
  (k = 5); inference 0.062 s -> 0.088 s -> 0.122 s. Tasks include restricted MuJoCo locomotion
  and Adroit, i.e. low-dimensional continuous actions.
- Best-of-K from a behaviour model: "Easy BCQ" (Brandfonbrener et al. Eq. 2) and SfBC (Park et al.
  Eq. 7) pick argmax Q among N behaviour samples.
- Multiple-hypothesis prediction (Rupprecht et al., ICCV 2017, arXiv:1612.00197; abstract only):
  reformulate a single-output model into multiple hypotheses with a "meta loss"; better than
  single-hypothesis models on four tasks.
- Best-of-n against a proxy over-optimises (critic file, Sec. 1.3: Gao et al., gold score
  R_bon(d) = d(alpha - beta d)).

### 4.2 Reading

- In our loss the averaging comes from the BC anchor (a regression to all setups of the context),
  not from the Q term, which is mode-seeking. Fixing the anchor (Sec. 2.4 (a)/(c)) removes most of
  the averaging before any change to the policy class.
- Cheapest real fix: a K-head deterministic actor (shared trunk, K = 3-5 linear heads of 15
  outputs). Train each head on score + anchor, with the anchor of head k assigned to the k-th
  cluster of the context's top setups (winner-take-all, MHP style), or use SAVO's successive
  surrogate. At deployment pick the head with the best pessimistic score. Cost for 15-D is
  negligible: one extra linear layer and K critic calls.
- Selection risk: argmax over K proposals is best-of-K against the proxy and adds exploitation
  (Gao et al.). Select with the pessimistic score (Sec. 5) and check with the referee test.
  Sending all K heads to the simulator in the online stage is a cleaner use of the K proposals.
- Diffusion-QL: the benefit comes from an expressive BC model in a multi-modal action space.
  For 15-D, a deterministic setup output, a frozen critic and a thesis framed on TD3, it adds a
  second model class, 4-5x inference cost and sampling noise. Rank it below the K-head actor.

---------------------------------------------------------------------------------------------

## 5. Which critic score the actor should maximise

### 5.1 Source says

- Q1 (TD3 rule): TD3 and the TD3+BC code use `critic.Q1(state, pi)` for the actor; the min is only
  in the critic target.
- min(Q1, Q2) as mu - beta*sigma with beta = 1 (Marino et al., following Ciosek et al.; Sec. 3.3).
  For the iterative (stronger) optimiser they needed beta = 1.5-2.5; for the direct actor larger
  beta did not help (App. A.4, Fig. 3).
- MSG (Ghasemipour, Gu, Nachum; arXiv:2205.13703; abstract only): policy optimised against the
  lower confidence bound of an ensemble with independently trained targets; independence is of
  "critical significance"; large gains on AntMaze. LCB coefficient not on the abstract.
- BRAC (Sec. 4.2): min of 2 critics slightly better than a weighted mixture "except in Hopper-v2";
  k = 1 sometimes fails.
- Design-Bench gradient ascent (critic file, Sec. 1.2): 5-ensemble min vs mean: Ant 0.479 vs
  0.445, D'Kitty 0.889 vs 0.892, Hopper 1.391 vs 1.586, Superconductor 0.506 vs 0.499 (no
  consistent winner); single model 0.293 on Ant.
- Eisenstein et al., "Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate
  Reward Hacking" (CoLM 2024, arXiv:2312.09244; full text via arXiv HTML). Aggregators mean,
  median, min, mean - 1*std. Best-of-n (App. A): tl;dr n = 64 win rate, pretrain ensembles: mean
  0.900, mean - std 0.895, median 0.889, min 0.883; single RM 0.853. "mean usually performing at,
  or near, the top"; differences between aggregators are small. RLHF: no clear winner. Ensembles
  whose members differ in pretraining seed "consistently outperform" ensembles differing only in
  fine-tuning seed. Hacks persist because "all members of the ensemble agree"; ensembles are not
  distance-aware.
- Coste et al. (critic file, Sec. 1.3): with 25% label noise, worst-case and uncertainty-weighted
  ensemble objectives "practically eliminate overoptimization" for best-of-n.
- I found no paper that ablates Q1 vs min(Q1, Q2) in the actor loss of TD3-style offline
  extraction, and none that compares aggregators for an amortised actor in offline MBO.

### 5.2 Reading

- With a frozen critic, the TD3 reason for Q1 (one critic call per actor step, symmetry with the
  online target) does not apply. Using Q1 alone lets the actor exploit errors that only Q1
  makes, which Q2 would flag.
- For two heads, min(q1, q2) = mean - |q1 - q2|/2, i.e. mean - 1 * (two-sample std with the
  N-denominator). Use it as the default. It costs nothing, and it is the beta = 1 point that
  Marino et al. found adequate for a direct (non-iterative) actor.
- Expose k in mean - k * |q1 - q2|/2 (or mean - k * std for a larger ensemble, critic file rec. 2)
  and tune k with the referee test together with the anchor weight. The two knobs interact. The
  evidence says the aggregator matters less than member diversity and the support regulariser
  (Eisenstein et al.; Design-Bench). Twin heads trained on the same data from different
  initialisations are the low-diversity kind.
- Compute the lambda scale (Sec. 2.1) on the same score the actor maximises.

---------------------------------------------------------------------------------------------

## 6. Offline-to-online with a few hundred costly evaluations; BO / CMA-ES baselines

### 6.1 Source says

- ReBRAC offline-to-online (Sec. 4.3, Tables 6-7): critic penalty off, actor penalty decayed
  linearly to half; total average 55.0 -> 91.1, regret 0.18 vs Cal-QL 0.44. Numbers above.
- Beeson & Montana, "Improving TD3-BC: Relaxed Policy Constraint for Offline Learning and Stable
  Online Fine-Tuning" (NeurIPS 2022 Offline RL Workshop; arXiv:2211.11802; abstract only): reduce
  the BC weight after initial training; continued offline training with less BC beats the original
  baseline and "enables stable online fine-tuning". Schedule not on the abstract.
- PEX, "Policy Expansion for Bridging Offline-to-Online RL" (Zhang, Xu, Yu; ICLR 2023;
  arXiv:2302.00935; abstract only): keep the offline policy in a policy set, add a new learnable
  policy, and compose them "in an adaptive manner" when acting. Selection rule not on the abstract.
- RLPD (Ball, Smith, Kostrikov, Levine; ICML 2023; arXiv:2302.02948; abstract here, details in
  critic file Sec. 2.1/5): 50/50 offline/online batches, LayerNorm, ensembles; "2.5x improvement"
  over existing approaches. Cal-QL: critic file Sec. 5.
- Budget scale of these methods: IQL fine-tunes for 1M online steps (Sec. 5.3, Table 2: total
  408.2 -> 597.7). They operate 3-4 orders of magnitude above our few hundred evaluations.
- CMA-ES (Hansen, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772; PDF Table 1):
  default population lambda = 4 + floor(3 ln n) (Eq. 48), mu = floor(lambda/2);
  c1 = 2 / ((n + 1.3)^2 + mu_eff) (Eq. 57). "We do not recommend to change this setting, apart
  from increasing the population size" (App. A).
- TuRBO (Eriksson, Pearce, Gardner, Turner, Poloczek; NeurIPS 2019; arXiv:1910.01739; ar5iv)
  budgets on <= 20-D problems: 6-D Hartmann and 10-D Ackley/Levy/Rastrigin 500 evaluations
  (batch 10, 20 initial); 12-D lunar lander 1,500 (batch 50); 12-D cosmology 2,000; 14-D robot
  pushing 10,000. Robot pushing: TuRBO-1 reaches mean/median reward about 9.4 after 2K samples vs
  EBO median 8.3 after 30K. On Levy, CMA-ES "seems stuck with suboptimal solutions"; on Ackley
  CMA-ES is "considerably slower than TuRBO".
- Contextual BO. Krause & Ong, "Contextual Gaussian Process Bandit Optimization" (NIPS 2011,
  pp. 2447-2455; search summary of the proceedings listing, PDF not opened): CGP-UCB, GP over the
  joint context-action space with composite kernels; sublinear contextual regret. Froehlich,
  Kuttel, Arcari, Hewing, Zeilinger, Carron, "Contextual Tuning of Model Predictive Control for
  Autonomous Racing" (arXiv:2110.02710, IROS 2022 per the DOI link; abstract only): contextual BO
  over MPC parameters with a learned-dynamics context; over 3,000 laps on 1:28-scale RC cars; fewer
  data than standard BO (no per-context numbers on the abstract).
- Meta-learned BO. FSBO, Wistuba & Grabocka, "Few-Shot Bayesian Optimization with Deep Kernel
  Surrogates" (ICLR 2021, arXiv:2101.07667; abstract only): a deep-kernel GP meta-learned across
  tasks and adapted "with few response evaluations"; HPO benchmarks.

### 6.2 Reading

- Arithmetic from Hansen Table 1 for n = 15: lambda = 4 + floor(3 * 2.708) = 12, mu = 6; c1 is
  about 2/266 = 0.0075, so the rank-one covariance update needs on the order of 1/c1 = 130
  generations (about 1,600 evaluations) to learn a full covariance. A few hundred evaluations per
  context give CMA-ES about 15-30 generations: mostly step-size adaptation around the start point.
  The CMA-ES baseline is therefore a local search, and its start point (data median, best real
  setup, or the actor's output) decides most of the result. Report it for each start point.
- The BO literature in <= 20-D uses 500-2,000 evaluations per problem (TuRBO table). With a few
  hundred evaluations in total across contexts, per-context BO from scratch is under-budgeted
  beyond a handful of contexts. The fair comparison: equal sim evaluations per context, BO and
  CMA-ES each warm-started from (i) the data and (ii) the actor's output. Use the critic as the
  GP prior mean (residual GP on sim - critic), which is the contextual/meta-BO idea in its
  simplest form.
- For the RL fine-tune, the transferable recipe at our scale (each "online step" is one
  simulator label): decay the anchor weight to about half (ReBRAC), mix game data and sim data
  50/50 in actor and critic batches (RLPD), and keep the offline actor's proposal as a standing
  candidate (PEX's idea) so a bad update cannot lose the offline baseline. Spend the budget in
  rounds (critic file, Sec. 5).

---------------------------------------------------------------------------------------------

## 7. Evaluating an offline actor without a simulator

Adds to the cross-fit referee protocol in the critic file (Sec. 3.2).

1. Amortisation gap (Amos Sec. 3.1.1/4.1.1; Marino et al. Sec. 4.2.4 protocol). For each context,
   run Adam on p (Marino used 100 steps, lr 5e-3) on the same regularised objective
   (pessimistic score + anchor), starting from pi(c). Report objective(p_GA) - objective(pi(c))
   on training contexts and held-out contexts (held-out drivers, held-out tracks). Large gaps on
   held-out contexts are the "struggle to generalize" failure (Amos Ch. 5). A per-context solver
   is then the fallback (Amos Sec. 5.2).
2. Referee score of the actor, not only of gradient ascent. Run the critic file's referee test on
   pi(c) for each anchor weight alpha and pessimism k, and plot referee gain vs distance to
   support (rise-peak-fall). Pick (alpha, k) at the distance budget where the referee gain peaks.
3. In-hull baselines under the same referee:
   - best real setup per context (oracle lookup by referee, an upper reference);
   - best real setup per context by the proxy critic (what the critic alone can pick);
   - top-10% filtered BC actor (DT %BC);
   - AWR/IQL-style extracted actor (Park et al.: stays in the convex hull);
   - context median setup and the driver's own setup p0.
   If the TD3+BC actor does not beat the AWR / best-by-critic baselines under the referee, the
   critic's extrapolation beyond the data is not trustworthy and the actor should stay in-hull.
4. Distance and validity: kNN distance to the context's (filtered) setups in normalised knob space
   (critic file); fraction of knobs at bounds; constraint violations before projection; optional
   CVAE log-density (SPOT) as a second support measure.
5. Stability: TD3+BC Sec. 4 found high checkpoint-to-checkpoint variance in all offline methods.
   Train for a fixed number of steps, report >= 5 seeds and the spread over the last N
   checkpoints, and report how far the proposed setup moves between checkpoints.
6. How many candidates to send to the simulator: ReBRAC's Expected Online Performance (Table 9)
   is the right lens. The expected best of k configurations tried online rose from 62.0 (k = 1) to
   75.6 (k = 10) on Gym-MuJoCo. With a few hundred sim evaluations, sending the top few
   (alpha, k, head) configurations per context costs little and protects against a bad offline
   choice.

---------------------------------------------------------------------------------------------

## 8. Learning-based vehicle setup optimisation, 2024-2026

- Subosits et al., arXiv:2412.03803 (Dec 2024), "Towards an Autonomous Test Driver: High-Performance
  Driver Modeling via Reinforcement Learning" (already known to the team; search summary only this
  session): an RL driver used to evaluate setup changes ("grip", "balance"). It is a driver model
  that evaluates setups. No setup policy.
- arXiv:2604.03023 (2026), "Behavior-Constrained Reinforcement Learning with Receding-Horizon Credit
  Assignment" (abstract only; authors and venue not extracted): a driving policy conditioned on
  professional drivers' reference trajectories, evaluated on whether it reproduces
  "setup-dependent driving characteristics consistent with the feedback of top-class professional
  race drivers". A driver surrogate again. No setup optimisation results on the abstract.
- Satujoda & Huggins, Vehicles 8(7):146 (2026), DOI 10.3390/vehicles8070146: staged search in the
  simulator plus a LightGBM response model (critic file, Sec. 4). No setup policy.
- Froehlich et al. (arXiv:2110.02710): contextual BO of MPC parameters, not car setup.
- In two searches I found no 2024-2026 paper in which an actor or policy outputs vehicle setups.
  An amortised setup actor conditioned on driver style and track appears to be new. Absence of
  evidence from two searches is weak; a targeted search of SAE / Vehicle System Dynamics would
  be needed before claiming novelty in the thesis.

---------------------------------------------------------------------------------------------

## Ranked recommendations for our actor (interpretation)

1. Objective: one-step regularised DPG on the frozen critic,
   L = -lambda * score(c, pi(c)) + mean_over_knobs (pi(c) - a_anchor)^2, with no target networks,
   no delay, no target smoothing and no exploration noise. Main sources: Brandfonbrener et al.
   (arXiv:2106.08909, Sec. 5-6); TD3+BC (arXiv:2106.06860, Eq. 3); ReBRAC Table 8 (actor penalty is
   the critical component, -84% without it); Park et al. Table 1 (DDPG+BC >= AWR in 15/16).
   Expected effect: stable training that cannot run away to the box bounds the way unconstrained
   ascent does.
2. Anchor to good real setups, not all setups: top-X% per context by critic score (start X = 10-25%,
   keep at least ~5 setups per context) or advantage-weighted BC (exp weights, clip 100). Test
   nearest-neighbour anchoring as a variant. Sources: DT Table 3 (10%BC 56.7 vs 100%BC 39.5);
   IQL Eq. 7; PRDC (abstract). Expected effect: removes the pull toward the mediocre context mean
   and most of the mode-averaging.
3. Score = min(q1, q2) by default, written as mean - k * |q1 - q2|/2 with k tunable; not Q1 alone.
   Sources: Marino et al. Sec. 3.3 / App. A.4; BRAC Sec. 4.2; Eisenstein et al. App. A. Expected
   effect: small, cheap extra robustness. The aggregator matters less than item 2 and critic
   diversity.
4. Scale: replace lambda = alpha/mean|Q| by a scale insensitive to the centring of q (batch std of the
   score, or a fixed lambda). Use TD3+BC's per-knob-mean BC convention, start near alpha = 2.5,
   sweep alpha in about {0.5, 1, 2.5, 5, 10}, and pick by the referee test at a distance budget,
   with a fixed weight (no adaptive alpha). Sources: TD3+BC Eq. 5, Fig. 6, App. B; code
   TD3_BC.py; BRAC Sec. 4.1. Expected effect: the anchor/Q balance means the same thing across
   batches and critics.
5. Architecture: MLP 2 x 256 ReLU (variant 3 x 256), no LayerNorm needed, z-scored continuous inputs
   (eps 1e-3), raw one-hot g, concatenation, tanh to the normalised knob bounds. Adam 3e-4,
   batch 256-1024, fixed step count, >= 5 seeds. Do not scale the actor. Sources: TD3+BC Table 4;
   ReBRAC Table 10, Sec. 4.5; SimBa Sec. 7.2; BRO. Expected effect: enough capacity for a 15-D
   output and less memorisation of per-context critic quirks.
6. Train for the deployment input: if g = uniform means "good across games", train on mixed-g
   inputs scored by the critic averaged over the 5 one-hot g. Source: none; this is a formulation
   decision for the architect and Ibrahim. Expected effect: the deployment output is optimised
   rather than an untrained interpolation.
7. Inequality constraint: reparameterise if simple; otherwise closed-form projection plus a
   violation penalty, scored on the projected setup. Source: Kasaura et al. RA-L 2023.
   Expected effect: guaranteed feasibility without optimisation-layer cost.
8. Next test: K-head actor (K = 3-5), heads anchored to different clusters of top setups, choose by
   pessimistic score or send all heads to the simulator. Sources: SAVO (arXiv:2410.11833);
   Diffusion-QL bandit (Sec. 4); MHP (ICCV 2017). Expected effect: covers distinct good setups at
   negligible cost.
9. Offline evaluation: amortisation gap vs per-context ascent, referee gain vs distance curves over
   (alpha, k), in-hull baselines (best-by-critic, 10%BC, AWR actor). Sources: Amos; Marino et al.;
   Park et al.; critic file Sec. 3.2. Expected effect: shows whether the actor adds anything beyond
   choosing among real setups.
10. Online stage: decay the anchor to about half, 50/50 game/sim batches, keep the offline actor's
    proposal as a standing candidate, send several (alpha, k, head) candidates per context.
    Baselines: CMA-ES (lambda = 12 for n = 15) and BO, each warm-started from data and from the
    actor, with equal sim budgets. Sources: ReBRAC Sec. 4.3, Table 9; RLPD; PEX; Hansen Table 1;
    TuRBO. Expected effect: a fair comparison at our budget, which is far below the budgets those
    RL methods were tested at.

## Alternatives and why they rank lower

- Keeping TD3's target networks, delayed updates and target-policy smoothing: no function with
  gamma = 0 and a frozen critic (Sec. 1.2). They add hyperparameters with no effect.
- Q1-only actor score: the TD3 rule exists for online compute and symmetry reasons. With a
  frozen critic it only exposes the actor to one head's errors (Sec. 5.2). No source shows it is
  better.
- Unregularised gradient ascent / OPEX on the critic: the exploitation failure (critic file
  Sec. 1.2, Design-Bench Ant 0.29); ReBRAC without the actor penalty loses 84%.
- AWR / IQL / AWAC extraction as the main method: cannot leave the convex hull of real setups and
  loses to DDPG+BC in 15/16 settings (Park et al.). Kept as a baseline.
- BEAR-style MMD or KL divergence constraints: BRAC found no divergence better than another and
  adaptive weights worse than fixed. They add a behaviour model for no shown gain over the MSE
  anchor.
- Value-penalty / critic-side penalties (BRAC-vp, ReBRAC beta2, CQL-type): the value penalty
  vanishes at gamma = 0; the critic is frozen; ReBRAC's critic penalty was worth -0.9% when
  removed.
- SPOT density constraint: principled and strong in its own D4RL runs (773.0 vs 677.4), but needs
  a CVAE on p given c and a lambda sweep. Use it only if filtered or nearest-neighbour anchors
  fail the referee test.
- Diffusion-QL: the multi-modal gain is real in its bandit example. Cost: a second model class,
  4-5x inference time, stochastic outputs. For 15-D the K-head actor gets most of the benefit.
- Bigger / SimBa-style actor: actor scaling "tends to reduce performance" (SimBa), "no benefits"
  (BRO). Our action is 15-D.
- Per-context BO or CMA-ES as the method instead of an actor: needs 500-2,000 evaluations per
  context for <= 20-D problems (TuRBO budgets; CMA-ES c1 arithmetic), does not generalise to
  unseen contexts, and does not match the thesis formulation. Use as baselines and as
  warm-started local refiners.
- Large-budget offline-to-online RL methods (Cal-QL, IQL fine-tuning): validated over about 1M
  environment steps. Only their principles (calibrated conservatism, mixed batches) transfer to a
  few hundred evaluations.

---------------------------------------------------------------------------------------------

## References

Opened in full (PDF, arXiv HTML or ar5iv) unless marked.

- Amos, B. Tutorial on amortized optimization. arXiv:2202.00665 (v5, Oct 2025). arXiv HTML.
- Fujimoto, S., Gu, S. S. A Minimalist Approach to Offline Reinforcement Learning (TD3+BC).
  NeurIPS 2021. arXiv:2106.06860. Code: https://github.com/sfujim/TD3_BC (TD3_BC.py, main branch,
  read 2026-11-22).
- Tarasov, D., Kurenkov, V., Nikulin, A., Kolesnikov, S. Revisiting the Minimalist Approach to
  Offline Reinforcement Learning (ReBRAC). NeurIPS 2023. arXiv:2305.09836.
  Code: https://github.com/DT6A/ReBRAC (not opened).
- Brandfonbrener, D., Whitney, W. F., Ranganath, R., Bruna, J. Offline RL Without Off-Policy
  Evaluation. NeurIPS 2021. arXiv:2106.08909.
- Park, S., Frans, K., Levine, S., Kumar, A. Is Value Learning Really the Main Bottleneck in
  Offline RL? arXiv:2406.09329 (v2, Oct 2024).
- Marino, J., Piche, A., Ialongo, A. D., Yue, Y. Iterative Amortized Policy Optimization.
  NeurIPS 2021. arXiv:2010.10670.
- Jain, A., Kosaka, N., Li, X., Kim, K.-M., Biyik, E., Lim, J. J. Mitigating Suboptimality of
  Deterministic Policy Gradients in Complex Q-functions (SAVO). arXiv:2410.11833 (v2).
- Wu, Y., Tucker, G., Nachum, O. Behavior Regularized Offline Reinforcement Learning (BRAC).
  arXiv:1911.11361.
- Wu, J., Wu, H., Qiu, Z., Wang, J., Long, M. Supported Policy Optimization for Offline
  Reinforcement Learning (SPOT). arXiv:2202.06239. Code: https://github.com/thuml/SPOT (not opened).
- Ran, Y., Li, Y.-C., Zhang, F., Zhang, Z., Yu, Y. Policy Regularization with Dataset Constraint
  for Offline RL (PRDC). ICML 2023. arXiv:2306.06569. Abstract only.
- Kostrikov, I., Nair, A., Levine, S. Offline RL with Implicit Q-Learning (IQL). arXiv:2110.06169.
- Chen, L. et al. Decision Transformer: Reinforcement Learning via Sequence Modeling.
  arXiv:2106.01345 (Sec. 5.1, Table 3).
- Wang, Z., Hunt, J. J., Zhou, M. Diffusion Policies as an Expressive Policy Class for Offline RL
  (Diffusion-QL). ICLR 2023. arXiv:2208.06193.
- Lee, H. et al. SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL. arXiv:2410.09754 (v2).
- Nauman, M. et al. Bigger, Regularized, Optimistic (BRO). NeurIPS 2024. arXiv:2405.16158 (via
  critic file).
- Perez, E., Strub, F., de Vries, H., Dumoulin, V., Courville, A. FiLM. AAAI 2018.
  arXiv:1709.07871. Abstract only.
- Kasaura, K., Miura, S., Kozuno, T., Yonetani, R., Hoshino, K., Hosoe, Y. Benchmarking Actor-Critic
  Deep RL Algorithms for Robotics Control with Action Constraints. IEEE RA-L 8(8):4449-4456, 2023.
  arXiv:2304.08743.
- Rupprecht, C. et al. Learning in an Uncertain World: Representing Ambiguity Through Multiple
  Hypotheses. ICCV 2017. arXiv:1612.00197. Abstract only.
- Ghasemipour, S. K. S., Gu, S. S., Nachum, O. Why So Pessimistic? (MSG). arXiv:2205.13703.
  Abstract only.
- Eisenstein, J. et al. Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate
  Reward Hacking. CoLM 2024. arXiv:2312.09244.
- Kallus, N., Uehara, M. Doubly Robust Off-Policy Value and Gradient Estimation for Deterministic
  Policies. NeurIPS 2020. arXiv:2006.03900. Abstract only.
- Beeson, A., Montana, G. Improving TD3-BC: Relaxed Policy Constraint for Offline Learning and
  Stable Online Fine-Tuning. NeurIPS 2022 Offline RL Workshop. arXiv:2211.11802. Abstract only.
- Zhang, H., Xu, W., Yu, H. Policy Expansion for Bridging Offline-to-Online RL (PEX). ICLR 2023.
  arXiv:2302.00935. Abstract only.
- Ball, P. J., Smith, L., Kostrikov, I., Levine, S. Efficient Online RL with Offline Data (RLPD).
  ICML 2023. arXiv:2302.02948. Abstract here; details in critic file.
- Hansen, N. The CMA Evolution Strategy: A Tutorial. arXiv:1604.00772 (Table 1, App. A).
- Eriksson, D., Pearce, M., Gardner, J. R., Turner, R., Poloczek, M. Scalable Global Optimization
  via Local Bayesian Optimization (TuRBO). NeurIPS 2019. arXiv:1910.01739.
- Krause, A., Ong, C. S. Contextual Gaussian Process Bandit Optimization. NIPS 2011, pp. 2447-2455.
  Proceedings listing via search; PDF not opened.
- Froehlich, L. P., Kuttel, C., Arcari, E., Hewing, L., Zeilinger, M. N., Carron, A. Contextual
  Tuning of Model Predictive Control for Autonomous Racing. arXiv:2110.02710. Abstract only.
- Wistuba, M., Grabocka, J. Few-Shot Bayesian Optimization with Deep Kernel Surrogates (FSBO).
  ICLR 2021. arXiv:2101.07667. Abstract only.
- Subosits, J. et al. Towards an Autonomous Test Driver. arXiv:2412.03803. Search summary only
  this session.
- Behavior-Constrained Reinforcement Learning with Receding-Horizon Credit Assignment.
  arXiv:2604.03023. Abstract only.
- Satujoda & Huggins. Vehicles 8(7):146, 2026. DOI 10.3390/vehicles8070146 (via critic file).
- Via the critic file (not re-opened): Design-Bench arXiv:2202.08450; Gao et al. arXiv:2210.10760;
  Coste et al. arXiv:2310.02743; EDAC arXiv:2110.01548; Cal-QL arXiv:2303.05479.

UNVERIFIED / gaps in this file: Kallus & Uehara bandit case; SPOT venue; venues of Park et al.,
SAVO, SimBa and Amos (not shown on the pages read); PEX selection rule; Beeson & Montana decay
schedule; Krause & Ong details; no paper found that ablates Q1 vs min in an offline actor loss; no
2024-2026 setup-policy paper found in two searches.
