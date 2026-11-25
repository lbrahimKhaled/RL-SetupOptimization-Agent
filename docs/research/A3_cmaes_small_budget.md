# A3: CMA-ES as a small-budget, noisy baseline for setup optimisation

Date: 2026-11-25. Author: web research for the setup-optimiser comparison (RL vs CMA-ES vs local
random search).

Conventions: "Source says" = quoted or paraphrased from a source I opened (section / table /
equation given). "Reading" = my interpretation or my own arithmetic. "Abstract only" = I opened only
the abstract page. UNVERIFIED = I could not open the primary source, or could not find the detail
in what I opened. "Search summary" = a detail seen only in a search-engine summary.

Problem as given: n = 15 knobs in [-1, 1]; one evaluation = one lap-time label (~4 min, noise
sd ~0.20 s on ~86 s); setup effects ~0.3-1.5 s; B = 48 = 6 batches of 8. Batch 1 = 8 shared good
game setups. Batch 6 = confirmation re-seeds of the top 4. CMA-ES therefore gets 32 search
evaluations = 4 generations at popsize 8 (about 2.1 x n evaluations).

Draft plan under review: pycma, popsize 8, sigma0 = 0.09, mean0 = best of batch 1,
bounds [-1, 1], seed = repeat index, 3 repeats per method.

pycma version note: latest PyPI release is cma 4.6.0 (15 Nov 2026, https://pypi.org/project/cma/).
Source quotes below come from the `master` branch on GitHub, fetched 2026-11-25. I did not record a
commit hash (UNVERIFIED that master equals 4.6.0). pycma is not installed in this repo's `.venv`.

---------------------------------------------------------------------------------------------

## 1. Are the pycma settings sensible?

### 1.0 What CMA-ES can learn in 4 generations (Reading, my arithmetic)

Hansen's tutorial gives the default learning rates (Hansen, "The CMA Evolution Strategy: A
Tutorial", arXiv:1604.00772v2, 2023, Appendix A, Table 1, Eqs. 48-58). I plugged in n = 15:

| quantity | lambda = 8 (mu = 4) | lambda = 12 (mu = 6, default) |
|---|---|---|
| mu_eff | ~2.60 | ~3.73 |
| c1 = 2 / ((n+1.3)^2 + mu_eff) | ~0.0075 | ~0.0074 |
| c_mu (Eq. 58) | ~0.0085 | ~0.0154 |
| c_sigma = (mu_eff+2)/(n+mu_eff+5) | ~0.20 | ~0.24 |
| d_sigma (Eq. 55) | ~1.20 | ~1.24 |
| generations in 32 evals | 4 | ~2.7 |

- The covariance matrix gets roughly 4 x (c1 + c_mu) ~ 6% new information over the whole run.
  C stays about 94% identity. Covariance adaptation is effectively off at this budget.
- Step size: with the tutorial update (Eq. 43-44) and p_sigma starting at 0, a run with
  uninformative (noise-dominated) ranking shrinks sigma by about 13% over 4 generations. With
  strongly consistent selection sigma can grow by at most roughly 1.2x per generation.
  pycma's exact sigma update may differ in detail (UNVERIFIED for pycma's internal variant).
- So, at this budget, CMA-ES behaves like a (4/4_w, 8)-ES: an isotropic Gaussian local search
  whose mean moves to a weighted average of the best 4 of 8, with a nearly fixed radius.
  **sigma0 is the main design choice. The algorithm cannot correct a bad sigma0 in 4 generations.**

### 1.1 popsize 8 vs default 12

Source says
- pycma default: `'popsize': '4 + 3 * math.log(N)'` (cma/options_parameters.py). For N = 15 this
  gives 12 (int of 12.1). Tutorial Eq. 48: lambda = 4 + floor(3 ln n), "can be increased".
- Tutorial, Appendix A, footnote 30: "Decreasing lambda is not recommended. Too small values have
  strong adverse effects on the performance." Same page: increasing lambda "usually improves the
  global search capability and the robustness of the CMA-ES".
- Loshchilov & Hutter, "CMA-ES for Hyperparameter Optimization of Deep Neural Networks", ICLR 2016
  workshop, arXiv:1604.07269, p. 1-2: "Larger values of lambda are also known to be helpful for
  noisy and multi-modal problems."
- pycma `CMA_mirrors` default is `popsize < 6`, so mirrored sampling is off at popsize 8.

Reading
- popsize 8 is below the default (8 vs 12), but not drastically. It matches the batch of 8, so each
  batch is one full generation. popsize 12 would give 2.7 generations and split generations across
  batches. popsize 16 would give only 2 updates.
- At this budget the covariance learns almost nothing at either size, so the choice is mostly
  "4 mean updates with weaker selection" vs "2-3 updates with stronger selection". I found no
  source that settles this for 4 generations. Keeping 8 is defensible; state the deviation from the
  default and the batch reason in the thesis.

### 1.2 sigma0 for a warm start in a [-1, 1] box

Source says
- pycma `fmin2` docstring: "``sigma0`` should be about 1/4th of the search domain width (where the
  optimum is to be expected)". For the full box (width 2) that is 0.5.
- Tutorial, Fig. 6, footnote 1: "The optimum should presumably be within the initial cube
  m +- 3 sigma (1,...,1)^T. If the optimum is expected to be in the initial search interval [a,b]^n
  we may choose the initial search point, m, uniformly randomly in [a,b]^n, and sigma = 0.3(b-a)."
- Same footnote: different search intervals per variable can be set via the diagonal of C,
  c_ii = (Delta s_i)^2, but "the Delta s_i should not disagree by several orders of magnitude".

Reading
- sigma0 = 0.09 means the draft assumes the optimum lies within about +-0.27 (3 sigma) of the best
  game setup in every knob. That is a local-polish assumption. It is defensible only if the sim
  optimum is believed to be close to the game setups.
- Signal vs noise (back-of-envelope, my assumptions): if one knob moved across its full range
  changes lap time by ~0.5-1 s, a per-knob step of sd 0.09 changes it by ~0.02-0.05 s. Summed over
  15 knobs, the true spread among 8 offspring is likely around or below 0.1 s. The label noise is
  0.20 s. Ranking would then be mostly noise, the mean would random-walk, and sigma would not grow
  (Sec. 1.0). Near a good setup the local slope is smaller still.
- I therefore suggest a larger sigma0, around 0.2-0.3 (1/10 to 1/7 of the box width), unless a
  cheap check shows that offspring at sigma0 = 0.09 already differ by clearly more than 0.2 s in
  true lap time. A data-driven option: set sigma0 from the per-knob spread of the 8 batch-1 game
  setups (see 1.6). This is a choice for Ibrahim; I cannot verify the local slope from here.
- For a fair comparison, local random search should use the same radius as CMA-ES sigma0.
  Otherwise the comparison measures the radius, not the algorithm.

### 1.3 Bound handling: BoundTransform vs BoundPenalty

Source says
- pycma default: `'BoundaryHandler': 'BoundTransform  # or BoundPenalty, unused when bounds in
  (None, [None, None])'` (cma/options_parameters.py).
- `BoundTransform` docstring (cma/boundary_handler.py): "Handle boundaries by a smooth, piecewise
  linear and quadratic transformation into the feasible domain." It uses
  `BoxConstraintsLinQuadTransformation` (cma/transformations.py): identity in [lb + al, ub - au],
  "typically about 90% of the interval", quadratic outside, with default
  `al = min((ub-lb)/2, 0.05 * max(|lb|, 1))`. For [-1, 1]: al = au = 0.05, identity on [-0.95, 0.95].
- `ask()` builds phenotypes with `into_bounds=self.boundary_handler.repair`
  (cma/evolution_strategy.py), so the returned candidates are already inside the bounds.
- `BoundPenalty` docstring: "Compute a bound penalty and update coordinate-wise penalty weights. An
  instance must be updated each iteration using the `update` method." Reference: Hansen et al.
  2009 (see 1.4).
- Tutorial, App. B.5: simple repair "is not recommended, because the CMA-ES makes implicit
  assumptions on the distribution of solution points, which can be heavily violated by a repair."
  Penalisation evaluates f at the repaired point plus alpha ||x - x_repaired||^2, with alpha chosen
  so both terms have similar magnitude.
- No pycma docstring I opened recommends one handler over the other.

Reading
- Use the default BoundTransform. It needs no penalty scale, and the penalty weights of
  BoundPenalty have only 4 updates to adapt. Log the phenotype (the in-bounds x actually driven).
- Caveat: if the batch-1 best setup has knobs within 0.05 of +-1 (game setups often sit at limits),
  samples there are folded back near the bound. That is acceptable, but note it.

### 1.4 Noise handling (UH-CMA / `noise_handler`)

Source says
- Hansen, Niederberger, Guzzella, Koumoutsakos, "A Method for Handling Uncertainty in Evolutionary
  Optimization With an Application to Feedback Control of Combustion", IEEE TEC 13(1):180-197,
  2009, DOI 10.1109/TEVC.2008.924423. Abstract only (via search summary; the HAL PDF was blocked):
  the method quantifies uncertainty from rank changes under re-evaluation and treats it; it
  "needs only a few extra function evaluations" and targets online optimisation.
- pycma `NoiseHandler` (cma/optimization_tools.py): signature
  `__init__(self, N, maxevals=[1, 1, 1], aggregate=np.median, reevals=None, epsilon=1e-7,
  parallel=False)`. `reevals` "by default set to ``2 + popsize/20``". When noise is detected it
  multiplies the evaluation count (capped by `maxevals`) and returns a sigma factor `alphasigma`
  ~ 1 + 2/(N+10). With the default `maxevals=[1, 1, 1]` the count cannot rise, so the response is
  only the sigma increase. Use: `fmin2(..., noise_handler=cma.NoiseHandler(N))`.
- Tutorial, p. 32: change defaults only by "increasing the population size lambda ... and possibly
  decreasing alpha_cov on noisy functions".

Reading
- At popsize 8, NoiseHandler re-evaluates ~2.4 candidates per generation: ~10 of the 32 search
  evaluations (~30%). With 4 generations it gets ~10 rank-change samples, too few for a reliable
  noise estimate. Its only action (sigma x ~1.08 per generation) adds at most ~1.36x over the run.
- Recommendation: do not use `noise_handler`. Get the same effect up front by choosing a larger
  sigma0 (1.2). Handle noise in the final pick through batch 6 confirmation.

### 1.5 Elitism

Source says
- pycma default: `'CMA_elitist': 'False  #v or "initial" or True, elitism likely impairs global
  search performance'`.
- Arnold & Beyer, "Local performance of the (1+1)-ES in a noisy environment", IEEE TEC 6(1):30-41,
  2002, DOI 10.1109/4235.985690. Search summary of the abstract: "overvaluation as a result of
  failure to reevaluate parental fitness leads to both reduced success probabilities and improved
  performance" (sphere model, infinite dimension). I did not open the full text.
- pycma result docs (CMAEvolutionStrategyResult2): `xbest` is the "best solution evaluated, this may
  not reflect a good solution under noise"; `xfavorite` is the "final distribution mean in
  "phenotype" space, considered to be the current best estimate of the optimum."

Reading
- Keep `CMA_elitist=False`. Under noise an elitist parent is a lucky lap that is never re-checked.
  The theory result is mixed (the 2002 paper also reports improved progress on the sphere), so the
  argument here is about the final pick, not progress speed.
- For batch 6, include `es.result.xfavorite` (the final mean) among the confirmation candidates, not
  only the top-4 noisy labels. pycma's own docs say xbest is unreliable under noise.

### 1.6 Using batch 1 beyond the mean

Source says
- pycma `'CMA_stds': 'None  # multipliers for sigma0 in each coordinate (not represented in C)'`.
- Tutorial footnote 1 (Fig. 6): per-variable search intervals via c_ii = (Delta s_i)^2.
- pycma `inject` docstring: "This is the preferable way to pass outside proposal solutions";
  passing (bad) solutions directly "via `tell` is likely to fail when ``CMA_active is True`` as by
  default." `tell(check_points=None)`: "only solutions that are not generated by `ask()` are
  possibly clipped (recommended)."
- Nomura et al., "Warm Starting CMA-ES for Hyperparameter Optimization", AAAI 2021,
  arXiv:2012.06932 (abstract only): initialise CMA-ES (mean and covariance) from prior-task
  solutions; "superior performance over the original CMA-ES as well as BO approaches" when prior
  knowledge exists; plain CMA-ES can exhaust a limited budget without improving.
  Implemented as `get_warm_start_mgd(source_solutions, gamma=0.1, alpha=0.1)` in the `cmaes`
  library (https://github.com/CyberAgentAILab/cmaes, README), whose `CMA(mean, sigma, cov)` accepts
  a full initial covariance.
- I found no documented pycma option for a full initial covariance matrix (UNVERIFIED either way).

Reading
- Eight points in 15-D give a covariance of rank <= 7. A full initial C cannot be estimated from
  batch 1. WS-CMA-ES is designed for many source solutions; with 8 it is thin.
- Cheap, defensible uses of batch 1:
  1. x0 = best of batch 1 (draft). Note the winner's curse: if the 8 setups were truly equal, the
     best of 8 noisy labels is ~1.4 sd (~0.28 s) optimistic. All methods share this, so it is fair.
  2. Per-knob scaling: `CMA_stds` proportional to the per-knob std of the 8 game setups, floored
     so no knob gets a near-zero step. This follows tutorial footnote 1.
  3. Do not `tell` batch 1 as a generation. It was not sampled from N(m, sigma^2 C) and would
     distort the step-size path.
- Information asymmetry: the RL critic uses all 8 batch-1 labels; CMA-ES uses only the best point.
  State this in the thesis, or give CMA-ES the per-knob scaling from item 2.

### 1.7 Other practical settings

Source says
- pycma `'seed': 'time  # random number seed for numpy.random; None and 0 equate to time'`.
- `'tolflatfitness': '1  #v iterations tolerated with flat fitness before termination'`;
  `'maxfevals': 'inf'`.

Reading
- **Bug risk in the draft:** seed = repeat index gives seed 0 for repeat 0, which pycma treats as
  "use the clock". Repeat 0 would not be reproducible. Use seed = repeat index + 1 (or any fixed
  non-zero offset).
- Run exactly 4 ask/tell cycles and do not stop on `es.stop()`. Set `maxfevals=32`. Raise
  `tolflatfitness` if failed laps get an identical penalty value.
- Give a failed lap (DNF) a finite, worse-than-worst value. pycma's handling of NaN was not
  checked (UNVERIFIED).

---------------------------------------------------------------------------------------------

## 2. Is CMA-ES with ~4 generations a credible baseline at this budget?

### 2.1 What benchmark studies say

Source says
- Loshchilov & Hutter 2016 (arXiv:1604.07269, p. 1): "While Bayesian optimization methods often
  perform best for small function evaluation budgets (e.g., below 10 times the number of
  hyperparameters being optimized), CMA-ES tends to perform best for larger function evaluation
  budgets". In their sequential 5-minute test (19 hyperparameters, 50 evaluations, lambda = 30,
  Fig. 2 left), the first 30 CMA-ES points are just samples from the initial Gaussian; TPE with
  Gaussian priors did best. One run per method, called a "toy example".
- Turner et al., "Bayesian Optimization is Superior to Random Search for Machine Learning
  Hyperparameter Tuning: Analysis of the Black-Box Optimization Challenge 2020", arXiv:2104.10201
  (NeurIPS 2020 competition track analysis). Setup is close to ours: "16 iterations with batch size
  of 8" = 128 evaluations, real ML-tuning objectives (Sec. 3.4). Table 4 (default package
  settings, normalised score, random search = 75.8): TuRBO 88.9, pySOT 88.4, Scikit-Optimize 88.1,
  Ax 87.0, GPyOpt 85.4, hyperopt 82.4, Nevergrad (1+1) 80.0, **pycma 78.7**, OpenTuner 76.9.
  Sec. 4.2: "Opentuner and pycma use EAs and are clearly not competitive with the BO packages."
  Sec. 4.3: "All of the top-20 participants used some form of surrogate-assisted optimization."
- Santoni, Raponi, De Leone, Doerr, "Comparison of High-Dimensional Bayesian Optimization
  Algorithms on BBOB", arXiv:2303.00890v3 (2024): BBOB, D = 10-60, budget 10D + 50, pycma default
  (random x0, step size 1, default popsize), 10 runs x 3 instances. "Vanilla BO performs better than
  CMA-ES for small dimensions and low budget"; in 10-D, "For a small evaluation budget, vanilla BO
  always performs better than CMA-ES". They "confirm the superiority of BO over CMA-ES for limited
  evaluation budgets" and point to trust regions as the most promising BO component.
- Arnold & Beyer, "A comparison of evolution strategies with other direct search methods in the
  presence of noise", Comput. Optim. Appl. 24:135-159, 2003, DOI 10.1023/A:1021810301763 (search
  summary of the abstract only): on a noisy sphere, for higher noise levels the step-length
  adaptation makes ESs more robust than the other direct search methods tested.

Reading
- 32 search evaluations = 2.1 x n. That is far below the ~10 x n where Loshchilov & Hutter say BO
  usually wins, and far below the budgets where CMA-ES shines. CMA-ES is known to be weak here.
- With a warm start and a sensible sigma0, CMA-ES at this budget is nearly a local random search
  with a moving mean (Sec. 1.0). Expect CMA-ES and local random search to perform similarly. If
  they do, that is the expected result, not a bug.
- CMA-ES is still a recognised, credible "standard EA baseline", and the warm start and shared
  batch 1 make it fair. It is not the strongest cheap baseline a reviewer would expect.

### 2.2 The alternative a reviewer would expect

Source says
- TuRBO: Eriksson, Pearce, Gardner, Turner, Poloczek, "Scalable Global Optimization via Local
  Bayesian Optimization", NeurIPS 2019, arXiv:1910.01739 (abstract only). It was the best default
  baseline in the BBO challenge with 16 batches of 8 (Turner et al. Table 4).
- Noisy batch BO: Letham, Karrer, Ottoni, Bakshy, "Constrained Bayesian Optimization with Noisy
  Experiments", arXiv:1706.07094 (abstract only): batch expected improvement for noisy
  observations; standard methods "degrade in performance when the noise level is high". This is the
  noisy EI used in Ax/BoTorch (Turner et al. Sec. 4.2: "Ax uses batch noisy EI (qNEI)").
- sep-CMA-ES: Ros, "Benchmarking sep-CMA-ES on the BBOB-2009 Noisy Testbed", GECCO 2009 workshop,
  p. 2441: diagonal C, and "the learning rate is increased by a factor of (n+3/2)/3". For n = 15
  that is 5.5x. (Original: Ros & Hansen, PPSN X 2008; not opened, UNVERIFIED exact factor there.)
- lq-CMA-ES: Hansen, "A Global Surrogate Assisted CMA-ES", GECCO 2019, pp. 664-672,
  DOI 10.1145/3321707.3321842; in pycma via `cma.fitness_models.SurrogatePopulation`
  (https://cma-es.github.io/lq-cma). Benchmarked on noiseless BBOB (search summary). Behaviour under
  0.2 s label noise: UNVERIFIED.

Reading
- Strongest cheap alternative: GP-based batch BO with a noise model (Ax/BoTorch qNEI) or TuRBO-1,
  both fed all 8 batch-1 labels as the initial design and run in 4 batches of 8. This is what a
  reviewer is most likely to ask for, given Turner et al. and Santoni et al.
- sep-CMA-ES (pycma `CMA_diagonal=True`) is a cheap ablation. Over 4 generations its diagonal would
  get ~5.5 x 6% ~ 35% new information, so per-knob scaling adapts somewhat. Still weak.
  (Whether pycma raises the learning rate in diagonal mode: UNVERIFIED.)
- (1+1)-CMA-ES is a poor fit: it is sequential (one candidate per update, so 7 of 8 parallel slots
  idle or wasted) and elitist under noise (1.5).
- Adding a BO baseline is a scope decision for Ibrahim.

---------------------------------------------------------------------------------------------

## 3. Are 3 independent repeats defensible?

Source says
- Colas, Sigaud, Oudeyer, "A Hitchhiker's Guide to Statistical Comparisons of Reinforcement
  Learning Algorithms", arXiv:1904.06979v2 (2022). Table 2 (power, two normal samples, alpha = 0.05,
  10,000 repetitions), at N = 3 per group, Welch t-test: 0.046 (effect eps = 0.5 pooled sd), 0.115
  (eps = 1), 0.370 (eps = 2). Mann-Whitney at N = 3: 0.000 for every effect size.
  Sec. 6: "Using the t-test or the Welch's t-test with small sample sizes (<5) usually leads to
  high false positive rate and would require very large relative effect sizes (over eps = 2) to show
  good statistical power." It warns against the bootstrap test for N < 50 and the permutation test
  for N < 10. Sec. 5: "If the sample size is small (e.g. <10), the most informative solution is to
  represent all learning curves in addition to the mean or median." Use Bonferroni for multiple
  comparisons.
- Colas, Sigaud, Oudeyer, "How Many Random Seeds?", arXiv:1806.08295 (2018), abstract only: seed
  count must be chosen from the desired power and effect size.
- Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS
  2021, arXiv:2108.13264 (abstract only): with "a handful of runs", report interval estimates,
  performance profiles and the interquartile mean (rliable library).
- Practice in the optimisation papers above: Turner et al. used N = 10 (feedback), N = 30 (final)
  and N = 100 repeats for the top 20, plus bootstrap rankings (Sec. 3.4, 4.1). Santoni et al. used
  10 runs x 3 instances. Loshchilov & Hutter used one run per method and framed it as a "toy
  example".

Reading
- With 3 repeats you cannot claim a significant difference unless the gap is above ~2 run-to-run sd
  (power 0.37 even then). A rank test cannot reach p < 0.05 at all with 3 vs 3.
- 3 repeats is defensible only as a descriptive case study: show every run, give median and range,
  and state the gap in seconds next to the 0.20 s label noise. Avoid the word "significant".
- If the 8 laps of a batch run in parallel, one repeat takes ~6 batches x 4 min ~ 25 min wall clock.
  Then 10 repeats per method is ~4 h. If so, 5-10 repeats is cheap and much stronger
  (UNVERIFIED: actual parallelism and wall clock).
- Make the design paired: same batch 1, same seed list across methods, and if the simulator allows,
  common random numbers for lap noise.
- Report the final setup of each run with independent re-evaluation outside the budget (e.g. 10
  laps: sd ~0.06 s). The batch-6 numbers (2 laps per candidate, sd ~0.14 s, plus selection bias) are
  too noisy to rank methods that differ by ~0.3 s.

---------------------------------------------------------------------------------------------

## Implications for us (interpretation)

1. The draft is mostly sound. Two changes matter: sigma0 (0.09 is probably too small to beat the
   noise) and the seed (0 means "clock" in pycma).
2. At 4 generations CMA-ES is close to local random search. A null result between them is
   expected. The baseline a reviewer will miss is noisy batch BO (qNEI) or TuRBO.
3. Give CMA-ES and local random search the same radius, and say so.
4. Use `xfavorite` (final mean) as one of the batch-6 confirmation candidates.
5. 3 repeats support description, not significance. More repeats are likely cheap if laps run in
   parallel.

---------------------------------------------------------------------------------------------

## Recommended settings

| Setting | Recommended value | Source |
|---|---|---|
| Library | pycma 4.6.0 (pin version) | https://pypi.org/project/cma/ |
| popsize | 8 (keep; state it is below default 12 because of batch 8) | options_parameters.py `popsize`; tutorial Eq. 48 and fn. 30 |
| CMA_mu / weights | default (mu = 4, log weights) | options_parameters.py `CMA_mu`; tutorial Table 1 |
| x0 | best of batch 1 (shared with all methods) | Reading; winner's-curse caveat (1.6) |
| sigma0 | ~0.2-0.3, or from batch-1 per-knob spread; keep 0.09 only if a check shows offspring differ by >> 0.2 s | tutorial fn. 1 (m +- 3 sigma); fmin2 doc (1/4 width); Reading (1.2) |
| CMA_stds | optional: per-knob from batch-1 std, floored | options_parameters.py `CMA_stds`; tutorial fn. 1 |
| bounds | [-1, 1] | given |
| BoundaryHandler | BoundTransform (default) | options_parameters.py; boundary_handler.py; transformations.py; tutorial B.5 |
| noise_handler | off | optimization_tools.py `NoiseHandler` cost (2 + popsize/20 per gen); Reading (1.4) |
| CMA_elitist | False (default) | options_parameters.py; Arnold & Beyer 2002 |
| CMA_active | True (default) | options_parameters.py |
| CMA_diagonal | 0 (default); sep-CMA (True) only as an ablation | options_parameters.py; Ros 2009 |
| seed | repeat index + 1 (never 0) | options_parameters.py `seed` |
| Termination | fixed 4 ask/tell cycles, maxfevals = 32, ignore es.stop() | options_parameters.py (`maxfevals`, `tolflatfitness`); Reading |
| Batch-1 use | x0 (and optional CMA_stds); do not tell as a generation | evolution_strategy.py `inject`/`tell` docstrings |
| Batch-6 candidates | include es.result.xfavorite | CMAEvolutionStrategyResult2 docs |
| Repeats | >= 5, ideally 10, if wall clock allows; else 3 as a descriptive case study | Colas et al. 2019 Table 2, Sec. 5-6 |
| Reporting | all runs, median + range, gap vs noise sd, independent re-evaluation of final setups | Colas et al. 2019; Agarwal et al. 2021; Turner et al. 2021 |
| Extra baseline (decision for Ibrahim) | batch noisy-EI BO or TuRBO-1 seeded with batch 1 | Turner et al. 2021 Table 4; Santoni et al. 2024; Loshchilov & Hutter 2016 |

## Could not verify

- pycma commit hash for the quoted master-branch source; whether master equals release 4.6.0.
- pycma's internal sigma update (vs tutorial Eq. 44) and diagonal-mode learning rates.
- A pycma option for a full initial covariance matrix.
- pycma behaviour on NaN fitness values.
- Full text of Hansen et al. 2009 (HAL PDF blocked), Arnold & Beyer 2002 and 2003, TuRBO, Letham et
  al., WS-CMA-ES, rliable (abstract or search summary only).
- Exact sep-CMA learning-rate factor in Ros & Hansen 2008 (only Ros 2009 opened).
- The lap-time slope per knob near the batch-1 setups (needed to set sigma0 by signal-to-noise).

## Sources

- Hansen, The CMA Evolution Strategy: A Tutorial, arXiv:1604.00772v2 (2023): https://arxiv.org/abs/1604.00772
- pycma default options: https://github.com/CMA-ES/pycma/blob/master/cma/options_parameters.py
- pycma boundary handlers: https://github.com/CMA-ES/pycma/blob/master/cma/boundary_handler.py
- pycma box transformation: https://github.com/CMA-ES/pycma/blob/master/cma/transformations.py
- pycma NoiseHandler: https://github.com/CMA-ES/pycma/blob/master/cma/optimization_tools.py
- pycma evolution_strategy (ask/tell/inject, fmin2): https://github.com/CMA-ES/pycma/blob/master/cma/evolution_strategy.py
- pycma API docs (fmin2, result): https://cma-es.github.io/apidocs-pycma/cma.evolution_strategy.html , https://cma-es.github.io/apidocs-pycma/cma.evolution_strategy.CMAEvolutionStrategyResult2.html
- pycma releases: https://pypi.org/project/cma/
- Hansen et al. 2009, IEEE TEC, DOI 10.1109/TEVC.2008.924423: https://www.cs.utexas.edu/~shivaram/readings/b2hd-HansenNGK2009.html
- Loshchilov & Hutter 2016, arXiv:1604.07269: https://arxiv.org/abs/1604.07269
- Turner et al. 2021, arXiv:2104.10201: https://arxiv.org/abs/2104.10201
- Santoni et al. 2024, arXiv:2303.00890v3: https://arxiv.org/abs/2303.00890
- Eriksson et al. 2019 (TuRBO), arXiv:1910.01739: https://arxiv.org/abs/1910.01739
- Letham et al., arXiv:1706.07094: https://arxiv.org/abs/1706.07094
- Nomura et al. 2021 (WS-CMA-ES), arXiv:2012.06932: https://arxiv.org/abs/2012.06932 ; cmaes library: https://github.com/CyberAgentAILab/cmaes
- Ros 2009, sep-CMA-ES on BBOB-2009 noisy: https://sci2s.ugr.es/sites/default/files/files/TematicWebSites/EAMHCO/contributionsGECCO09/p2441-ros.pdf
- Hansen 2019, lq-CMA-ES, DOI 10.1145/3321707.3321842: https://cma-es.github.io/lq-cma
- Arnold & Beyer 2002, DOI 10.1109/4235.985690: https://eldorado.tu-dortmund.de/handle/2003/5384
- Arnold & Beyer 2003, DOI 10.1023/A:1021810301763: https://eldorado.tu-dortmund.de/handle/2003/5424
- Colas, Sigaud, Oudeyer, arXiv:1904.06979v2: https://arxiv.org/abs/1904.06979
- Colas, Sigaud, Oudeyer, arXiv:1806.08295: https://arxiv.org/abs/1806.08295
- Agarwal et al. 2021, arXiv:2108.13264: https://arxiv.org/abs/2108.13264
