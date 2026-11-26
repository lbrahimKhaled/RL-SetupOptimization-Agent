# A3 S3 + S4: choices made where the spec is silent (for one architect review)

Spec: `docs/specs/A3_single_track_final.md` v2 (§0, §0b, §5–§7). Code: `rlsetup/a3/{search,gp,baselines,curves}.py`
(S3), `rlsetup/a3/{ensemble,s4a,rl,qss3}.py` (S4), `scripts/a3_search.py`, `scripts/a3_s4a.py`.
Tests: `tests/test_a3_search.py`, `tests/test_a3_rl.py`.
Each item gives what the code does and why. "PLACEHOLDER" marks a number with no evidence behind it yet.

## Common search rules (S3, every driven method)
1. **Setup identity.** A setup is its exact physical vector (`setup_key`). The 0.02 tolerance only decides whether
   a new proposal is a duplicate. It does not merge labels of nearby setups.
2. **H(n) "reliable setup".** A setup qualifies only if all its labels so far are reliable. A setup with one
   unlabelled seed drops out of H(n) even if its other labels are good.
3. **H(48) = the final pick.** It is the best mean label among the batch-6 setups (all labels reliable). It is not
   the H rule over all 48 evaluations, which could pick an unconfirmed 1-seed setup. The spec states H(48) = the
   final pick, so the final-pick rule wins.
4. **Repairs.** Every method bisects toward H(n), 10 halvings (step fraction to 2⁻¹⁰), including CMA-ES and TuRBO.
   The spec says "the method's incumbent"; H(n) is the only incumbent that every method has.
5. **Duplicates.** < 0.02 (Euclidean, p units) from any driven point *or from a point already accepted into the
   same batch*. They are checked after the repair. A duplicate is dropped and the method proposes again. A batch is
   abandoned with an error after 500 proposals.
6. **Batch 6 slots.** Rank i (0-based) gets indices 40 + 2i and 41 + 2i. If fewer than 4 reliable setups exist, the
   empty slots stay unused and are logged; `check_budget` accepts them.
7. **Crashed jobs.** Within one invocation `a2_pilot.cmd_run` is called twice, so a failed job gets one retry with
   the same seed. A job still without a result is unreliable (no number) and its batch is closed.
8. **Lockstep rounds.** Every round holds one batch number for all runs (method × repeat), so the scheduler is full.
   QSS-CMA ends after its batch 2.
9. **Job specs are method-independent.** Group `a3s3`, name `x<setup_key>`, and a constant source/tag. So the
   (setup, seed) cache spans methods and repeats, and the shared batch 1 is driven once per repeat.
10. **Shared batch 1.** `joblist.c2` on the R6b base setup (bcn_f1_best, the same as R5). Checked: it reproduces A2
    lookup01–08 exactly (max |Δx| = 0).
11. **Smoke.** B = 16 means batch 1 plus one method batch. No confirmation batch (the confirmation is unit-tested).

## CMA-ES (driven)
12. **Repairs are Baldwinian.** pycma is told the asked solution with the label of the repaired point that was
    driven. Repairs are rare (K_b or lift limits only, since BoundTransform keeps points in the box). Telling a
    non-ask solution is what the research note warns against with CMA_active.
13. **Duplicates** are replaced with `es.ask(1)` in the same generation. The dropped point is never told; `tell`
    always gets exactly 8 solutions.
14. **Unreliable placeholder** = max(reliable labels of the generation ∪ worst label told so far) + 1.0 s. If
    nothing is finite, 1e4.
15. **Settings.** `tolflatfitness` 10⁶. `verb_log` 0, so pycma writes no `outcmaes` files. `bounds` are given per
    knob.
16. **xfavorite** is repaired toward H(40) before the duplicate check.

## TuRBO-1
17. **GP data.** The GP is fitted on every reliable evaluation; repeated seeds of a setup are separate rows. The
    centre is chosen among distinct reliable points.
18. **GP bounds.** Length scale [0.01, 4], signal variance [0.05, 20], length-scale init 1.0. These are the TuRBO
    code's [0, 1]-box values scaled to [−1, 1]. **PLACEHOLDER** until web-research §11.1. The constant mean is
    profiled out (GLS).
19. **Thompson sampling.** 32 joint draws on 4,096 scrambled Sobol points (seeded from the method RNG). Draws are
    used in order, and a candidate already taken is excluded, so the batch is distinct. More draws are made if
    duplicates use them up.
20. **No-label batches.** A batch with no reliable label counts as a failure. TuRBO with no reliable label at all
    stops with an error.
21. **Separate GP class.** `rlsetup/a3/gp.py`. `critic2.GP` is unchanged so the A2 results stay reproducible.

## Local random search, QSS-CMA, Z_QSS
22. **Local random search** clips to [−1, 1] before the feasibility check, as the A2 pert arm did. The spec only
    says "infeasible → bisect".
23. **QSS-CMA, infeasible points.** An infeasible QSS point is told the placeholder and is never a top-4 candidate.
24. **QSS-CMA top 4.** The 4 best feasible QSS points, ≥ 0.1 apart and not within 0.02 of a driven point (ties: the
    earlier generation). Each gets 2 seeds at indices 8–15 in QSS rank order.
25. **QSS-CMA checkpoints** are saved every 10 generations.
26. **Z_QSS** = the single best feasible QSS point of QSS-CMA (§5 settings, seed 1) from `a1_median_seed0`.

## S5 hooks
27. **Re-test list.** H(n) setups within 0.02 of an S5-final setup or of each other are merged.
28. **Reach rule.** "Reliable" = all seeds labelled for a 4-seed setup, ≤ 1 missing for a setup with ≥ 10 seeds.
    The rule needs ≥ 2 labelled pairs for a t interval.

## S4a (`docs/results/A3_S4a_replay.md`)
29. **Critic settings.** Every fold uses the fixed S4 critic settings (w_drv 1, 4,000 steps). A2 ran a per-round
    CV instead (its round 2 chose 2,000 steps).
30. **R6b fold contents.** 19 setups at 10k: D-1 source jobs, D-2 10k snapshots (the learning rate is constant, so
    a 10k snapshot of a 30k run equals a 10k run; S2 verified this bit-exactly), D-3 native, and the S2 ablations.
    The S2 check job (a duplicate of a D-1 label) is excluded. Each setup's label is the mean of its reliable seeds.
31. **R6b QSS rows.** The A2 batches (same base setup and car, driver-independent) plus each training setup's own
    QSS lap. The held-out setup's QSS row is removed, including any A2 batch point within 1e-6.
32. **Top-3 regret** = mean label of the picks minus the mean of the 3 best. If several arms beat the default on all
    folds: the lowest mean regret wins, then the higher mean Spearman, then the ARMS order.
33. **LCB definition.** LCB on q = mean − k·std, which is the same as mean_y + k·std_y on lap units. The std is the
    population std (ddof 0) over the 5 members.

## RL agent (S4)
34. **Critic settings.** w_drv 1 and 4,000 steps, fixed with no per-batch CV (**PLACEHOLDER**: A2 round-3 CV
    choice).
35. **Member seeds** are 10 r + m, so r = 0 gives 0–4 and members 0/1 equal the A2 twin seeds. The bootstrap is by
    setup_key with rng(seed).
36. **Label units.** y_drv = % vs C = the D-3 native 10k mean (87.044 s). y_qss = % vs the native QSS lap (84.738 s).
    Both are frozen in `prep.json`.
37. **Driven rows.** One row per reliable evaluation; seeds of one setup are separate rows.
38. **QSS rows.** The A3 QSS batch, all sweeps so far, and the QSS lap of every driven setup (`qss_lap_s` from its
    result). QSS laps above 1.2 × the reference count as failures (the A2 rule).
39. **Sweeps.** ±0.1 one-knob moves around the top-3 reliable setups, feasible and new points only. They accumulate
    over batches.
40. **Anchors.** The top max(3, ⌈0.25 n⌉) reliable setups by mean label (n = reliable setups); H(n) is anchor 0.
41. **Actor.**
    - A residual head on the frozen A1 encoder, with |delta| ≤ the current ball radius r.
    - Adam, lr 0.025, 250 steps (**PLACEHOLDER**: the A2 local-actor values). Head seed 1000 r + 10 b + i.
    - λ = α r / (7.5 G) with α = 1 and G = median |∇_p Q1| at the anchors.
    - No K_b or lift penalties in the loss; the feasibility repair handles them.
42. **A1 encoder.** The A1 delivery seed 0 (`seed0.pt`), pinned by sha256 in `a2_finalize/local_actor/screen.json`,
    with the Barcelona median-style state of its C3 critic (as the A2 local actor).
43. **Actor outputs** are moved radially into the ball around H(n). An output within 0.1 of an earlier one (anchor
    order) is dropped.
44. **Perturbations.** 256 points uniform in the ball (radius r·U^(1/15)), clipped to [−1, 1], infeasible ones
    dropped before ranking. RNG = default_rng(r + 1), carried across batches.
45. **Batch queue.** The actor output at H(n), then up to 3 more actor outputs by score, then perturbations by
    score. Other actor outputs are not used ("up to 4 actor outputs"). If duplicates exhaust the queue, 256 fresh
    unscored perturbations are appended.
46. **Ball rule.** H(n)'s label is its in-search mean label at the start of the batch. A batch with no reliable
    label counts as "not improved" (× 0.5).
47. **Production output.** After batch 6: refit on all 48 labels, one forward pass at the final pick with the
    current r, project into that ball, repair toward the pick. Stored in `state/rl_r*/run.json` →
    `info.production`.
48. **Z_RL.** Critic on the A3 QSS batch only (residual 0), member seeds of r = 0, actor at `a1_median_seed0` with
    r0 = 0.35, head seed 0, repair toward the anchor.
49. **A3 QSS batch (`qss3.py`).**
    - ±0.15 / ±0.3 sweeps around native and the 8 lookups.
    - All A1 delivered proposals.
    - 200 support-box draws with seed 20261126.
    - Mapped onto bcn_f1_best and deduplicated by setup_key.
    - Built and computed by `a3_search.py prepare`; hash in `runs/a2_pilot/a3_s4_prep/prep.json`.
50. **When the S4 manifest is frozen.** The bars (0.40 s, δ 0.15 s, 3-of-5 claim), the reach rule, the seed lists,
    `prep.json` (QSS batch hash, Z_RL, Z_QSS, S4a arm) and the RL / critic configs are hashed into
    `runs/a2_pilot/a3_s4/protocol.json` at the first `run`, not at `prepare`. Ibrahim can still change a bar until
    launch (§0 Q2/Q3).
51. **Actor objective.** The actor always ascends member-0 Q1, whatever S4a picks (Q9). S4a only changes the
    selection score.
52. **Cost between rounds.** Each RL run refits 5 members and trains the anchor heads in the planning phase, while
    the 8 job slots are idle (estimated 1–2 min per run per batch, serial over repeats; not measured on the real
    critic). It is also not parallel across repeats.

## Prepare outputs (`a3_search.py prepare`, 7.9 min wall on 8 processes; no driven job)
- **A3 QSS batch.** 681 unique feasible points (spec "about 1,000"):
  - sweeps: 441 of 540 feasible (moves out of [−1, 1] or infeasible are recorded, not replaced);
  - 40 A1 proposals;
  - 200 support-box draws (90 redrawn).
  - That gives 675 QSS rows after the failure filter; hash 187dffbca1f9d32f.
- **Z_RL.** It moved 0.266 from `a1_median_seed0`, inside the 0.35 ball, with no repair. The critic claims −3.09 %,
  which is a QSS-head claim because the residual is 0 with no driven rows.
- **Z_QSS.** QSS 80.23 s, found in generation 147 of 150. It is 2.45 (p units) from `a1_median_seed0`, so the
  driver-free QSS optimum lies far away. Compare S2: QSS lookup02 83.23 s.
- **Real-plumbing dry check** (real A1 encoder, C3 q1, OCD feasibility and QSS pool, fake labels; not a run):
  one RL `begin_batch` took 16 s, and the batch of 8 had 3 actor outputs + 5 perturbations, all inside the ball.
