# C3: setup critic trials on all F1 game data

Status: DRAFT for architect review. Builds on C2 (docs/specs/C2_style_critic.md, C2_review.md, C2b_addendum.md, C2b_deviation_rulings.md; results docs/results/critic_c2.md). Everything in C2 that this file does not change stays binding (labels, nuisance, style transform, folds, guard, twins, bundle interface).

Research inputs: docs/research/f1_2020_23_24_setup_units.md (older-game menus), docs/research/critic_for_td3_actor.md (critic design for a gradient-following actor).

## 0. Ibrahim's decisions (22 Nov 2026, binding)

1. Goal: the best setup critic we can build from **all** available F1 game data.
2. **Hard rule:** the 15 OCD knobs of C2 (`KNOB_ORDER`, same units, same [-1, 1] normalisation) are inputs to every model in every trial. No knob is dropped, merged, or hidden from the model. Tyre pressures and brake pressure stay out.
3. **Trial 1:** fuse the per-group heads into one network that sees all 15 knobs together (plus style, track, game).
4. **Trial 2:** bigger group heads. Sweep the size and stop at the line before overfitting.
5. **Trial 3:** a segment-response critic inspired by Satujoda & Huggins 2026 (Vehicles 8:146): setup + segment context -> per-segment time and telemetry responses, summed to lap time. It becomes **critic 2** (the screening lap-time predictor). Inspiration only: no GT3 data, no copied code. It must be differentiable in p (neural, not LightGBM).
6. Older games F1 2020, F1 23, F1 24 are mapped and used as much as possible.
7. Every trial is trained and evaluated in **two data rounds**: E (everything) and T (telemetry rows only).
8. Map rules for the older games:
   - click -> fraction of that game's own menu range -> the same physical span the F1 25/26 map uses (`sources/f1_game_map.py`); camber and toe map directly in degrees; a per-game flag absorbs level differences; every older-game constant is labelled "assumed".
   - diff: F1 2020 and F1 23 lock = (pct - 50) / 50 (50 % = open, the F1 24+ meaning); F1 24+ unchanged (pct / 100).
   - suspension: every game's slider maps to OCD ride frequency, flagged as an assumption (F1 24+ heave spring vs earlier combined spring is left to the game flag).
9. TD3 matters: a critic that scores better offline but gives the actor a worse gradient must not win (section 5).

## 0b. Ibrahim's answers to the architect review (22 Nov 2026, binding; C3_review.md questions)

1. F1 2020 and the OCD box: option (a). Keep only F1 2020 rows inside the OCD box (C2 box rule; about 206 of 846 F1 2020 pairs survive). The per-game <= 5 % drop stop rule is waived for F1 2020 only; report its drop counts per knob. F1 23-26 keep the C2 rule.
2. Barcelona target = the OCD Catalunya file (TUM, the 2007-2020 layout with the final chicane; docs/research/f1_game_track_layouts.md). Ibrahim: his AC Barcelona is very close to it. Barcelona results are reported on rows whose (game, layout) matches it (F1 2020 Spain) and on all Spain rows, both labelled.
3. Query game at OCD/AC: not decided yet. Implement as a config (`query_game`: `uniform` over the round's games, or a single game) and report TD3-test and Barcelona results for `uniform` and `F1_2020`. Ibrahim chooses after seeing them.
4. Per-game steering rescale before style extraction (C3-R6): approved, labelled assumed. Check first whether any capture has a front-wheel-angle channel that would measure it instead.

Track layouts: keys (game, layout) per C3-R5 with the pinned centre lines of docs/research/f1_game_track_layouts.md (measure each polyline length before use). Vietnam / tracks with no passing geometry: NaN geometry numbers as C2 (nothing dropped).
Evaluation-only dependency: scikit-learn may be used by the TD3-test referees (lazy import, never imported by critic model or bundle code).

## 0c. TD3 alignment (Ibrahim, 22 Nov 2026: "build the critics according to the TD3 paper")

Source: Fujimoto, van Hoof, Meger 2018, "Addressing Function Approximation Error in Actor-Critic Methods", arXiv:1802.09477 (Algorithm 1, eq. 15, Sections 4.2, 5.3, Appendix C, Table 3, Appendix D), and the official code github.com/sfujim/TD3 TD3.py. Verified facts:
- Two critics Q1, Q2, independently initialised and trained, no shared weights (Section 1, Algorithm 1; TD3.py l1-l3 / l4-l6).
- Critic input = state and action concatenated at the first layer (TD3.py `sa = torch.cat([state, action], 1)`). Paper Appendix C: (state dim + action dim, 400) ReLU, (action dim + 400, 300) ReLU, (300, 1) (the action is fed again into layer 2). Code: 256-256 ReLU.
- Both critics regress the same target y: critic loss = MSE(Q1, y) + MSE(Q2, y) (Algorithm 1; TD3.py). y uses min(Q1', Q2') of the target critics; with gamma = 0 (our one-step setup) y = r and the min, target networks, target policy smoothing and policy delay do not enter the critic target.
- The actor is trained on Q1 only: actor loss = -Q1(s, pi(s)) (Algorithm 1; TD3.py `self.critic.Q1`).
- Table 3: Adam, critic lr 1e-3, batch 100, no critic regularisation, no observation normalisation, no gradient clipping (code: lr 3e-4, batch 256).
- Target policy smoothing: action noise N(0, 0.2) clipped to +-0.5 (Section 5.3, Appendix D), "similar actions should have similar value".

Binding consequences for C3 (details open to architect review):
1. **Interface of every delivered critic = the TD3 critic interface:** `forward(state, action) -> (q1, q2)`, `Q1(state, action) -> q1`, with state = (style s~, track z, game g) and action = p (the 15 knobs, [-1, 1]); q = -J. TD3's actor will follow Q1; `q_min = min(q1, q2)` remains available for pessimism / reporting. The C2 bundle functions (`knob_feasibility`, `support_box`, guard, e clipping) stay.
2. **Twins the TD3 way:** Q1 and Q2 independently initialised (different seeds), trained jointly on the same rows and the same target with loss MSE(Q1, y) + MSE(Q2, y) (plus the C2 nuisance and guard terms, applied to each). This replaces C2's bootstrap-by-setup-hash twins as the default; the bootstrap twins are reported once as a comparison.
3. **T1 (fused network) takes the TD3 critic layout:** state and action concatenated at the input. Two TD3 reference points are added to the T1 capacity sweep and always reported: (a) **TD3-paper**: (state + action -> 400) ReLU, (action + 400 -> 300) ReLU, (300 -> 1); (b) **TD3-code**: (state + action -> 256) ReLU, (256 -> 256) ReLU, (256 -> 1). Each also in a SiLU + LayerNorm variant (research note: smooth dq/dp, bounded off-support), so ReLU vs SiLU is measured, not assumed.
4. **Action smoothing as training regulariser:** the analogue of target policy smoothing for gamma = 0: during critic training, a variant adds clipped Gaussian noise to p (sigma 0.2, clip 0.5 in normalised units, then clipped to [-1, 1]) to the inputs of the regression. Reported as a variant of the selected T1 / TD3 critic (on / off), judged by the TD3 test.
5. **Optimiser:** Adam lr 1e-3 (paper Table 3; = C2), batch 256 (C2; TD3 code). No weight decay on the TD3-reference points (paper: critic regularisation none); early stopping on held-out folds stays (offline supervised training needs it).
6. T2 (group heads) and T3 (segment critic) keep their own internals but expose the same twin interface (two independently initialised copies).
7. The TD3 test (section 5) ascends on **Q1** (what the TD3 actor follows), and also reports the ascent on q_min.

## 0d. Ibrahim's decisions after implementation (22 Nov 2026, binding)
1. Query game at OCD/AC = `uniform` over the round's games. Supersedes 0b.3: `uniform` is the delivered setting; `F1_2020` is reported only as a comparison.
2. Activation tie (C3-T4.5) -> ReLU. Applied at selection when the results are written; `ACTIVATION_TIE_DEFAULT` in `c3_config.py` is switched to `'relu'` after the running jobs finish (editing it now would change the code digest the running jobs resume on).
3. Offline actor: not part of C3. The TD3 test stays as specified (Q1 ascent from real setups, referees, controls); a trained actor is the next stage.

## 1. Data

### 1.1 Sources (loaders take new files without code changes, C2 rule)

| Source | Rows | Has telemetry | New in C3 |
|---|---|---|---|
| `setup_data/` F1 25 + F1 26 exports (C2 rows A) | ~20.2k after filters | 618 exact | no |
| `~/Downloads/f1_setups_with_actual_telemetry/` per-game `data/` (setups, laps, graph_*.csv, time_mapping.csv, lap_statistics.csv) | 1,448 (F1 2020 256, F1 23 294, F1 24 214, F1 25 332, F1 26 352) | all | F1 2020/23/24 (764) |
| `~/Downloads/f1_2020_all_team_setups.csv` (+ `f1laps_f12020_all_teams_clean.csv`, dedup by setup id / URL) | ~2.3k | no | yes |
| per-game `meta_analysis/` | aggregates | no | C2 B21 rule unchanged (not adopted unless it passes) |

The Downloads folder is read in place or copied into `setup_data/` (gitignored). Usernames never enter git or test fixtures.

### 1.2 Older-game knob map (decision 8)

Menu ranges from the research note (table per game). For each click knob: `frac = (c - c_min) / (c_max - c_min)`, then the F1 25/26 physical formula evaluated at `c25 = c25_min + frac (c25_max - c25_min)`. Wings, suspension, bars, ride heights follow this. Camber and toe: degrees as published, same signs as F1 25 (front toe-out +, rear toe-in -); F1 2020 labels unconfirmed -> "assumed". Brake bias pct / 100. Diff per decision 8. The C2 box check and its ≤ 5 % drop rule apply per game; report per-knob drop counts. Engine braking (F1 24) has no OCD knob: not an input. F1 24 rows dated on/after 10 Jun 2024 and 8 Jul 2024 (physics patches) get a nuisance level `patch_era`, training only.

The game one-hot g grows from 2 to 5 columns. At an OCD/AC query g is uniform over the games in the chosen round (C2 R8 rule).

### 1.3 Labels, nuisance, style

- Label: C2 B1 unchanged (% gap to the robust median of (game, track, session)).
- Nuisance (training only, never in q): C2 set + game (5 levels) + `patch_era`.
- Style: the C2 pipeline (25 Hz resample, geometry gate, style-rl port, B4 transform) run on all 1,448 telemetry laps. Older games need the geometry gate per track; tracks without a passing geometry get NaN numbers as in C2. Report style coverage per game. The three `L_*` line numbers stay held out (no positions exist in any game: every `racing_line.csv` is empty).

### 1.4 The two rounds

- **Round E (everything):** all rows A of all games (F1 25/26 exports, F1 2020 team setups, the 1,448 telemetry setups), style where available (critic 1 trains on rows with style, as C2).
- **Round T (telemetry only):** only the 1,448 telemetry rows (Time Trial, dry). Every row has style and segment targets.

Folds: C2 F_cell / F_person / F_hash definitions, keyed to each round's data hash. Every trial within a round uses identical folds and seeds (paired comparisons).

### 1.5 Segment table (Trial 3)

- Per telemetry lap: reconstruct time vs distance from `time_mapping.csv` (unit not declared by the source: verify against lap time and with the C2 R3 closure check before use; laps failing it get no segment targets).
- 50 segments of equal normalised lap distance (paper's choice; sensitivity 40 / 50 / 100 reported once on the winning setting only).
- Targets per segment: time share (segment time / lap time), mean / min / max speed, mean throttle, mean brake, mean |steer|, mean tyre temperature per axle where recorded (masked otherwise; F1 2020 has none). Each target standardised per (track, segment) on training folds.
- Segment context (inputs, never from the lap's own telemetry): segment index position (sin/cos of normalised distance), the segment's geometry features from the track centre line (mean |kappa|, max |kappa|, signed mean kappa, distance to the next and previous corner), and the track z. No lap-specific value is an input.

## 2. Common model rules

- Inputs: p (15), z (5), g (5), style s~ (9) through the C2 encoder e = W s~ for style critics. SiLU everywhere (smooth dQ/dp).
- Output J = % gap; q = -J. Nuisance outside q. C2 guard, twins, centring, frozen `scale` / `b` for fine-tune, e clipping, bundle interface (`q`, `q_min`, `knob_feasibility`, `support_box`) unchanged.
- **Hard-rule test (mandatory, every trial):** a test asserts each model's p input has 15 columns in `KNOB_ORDER`, and that dq/dp_k is finite and non-zero for every k on a batch of training rows (no knob unobserved).
- Width >= 64 or depth >= 2 inside a head or the fused net: LayerNorm after each hidden linear layer (research note, RLPD / BRO / Bjorck et al.). Report the same size without LayerNorm once, at the selected size.

## 3. Trials

### T0 — C2 baseline on the new data
C2 critics 1, 2 (C2 full MLP), 3 retrained unchanged on each round. Every comparison below is paired against T0 on the same folds.

### T1 — fused network (critics 1 and 3)
One MLP f(p, z, g [, e]) -> J replaces the sum of group heads. Critic 3 = style off; critic 1 = style on via e (C2 B9-style initialisation: copy critic 3, style weights zero).

### T2 — bigger group heads (critics 1 and 3)
Same PCA groups as C2 (re-fitted in fold). Each head width x depth.

### Capacity sweep and the overfitting line (T1 and T2)
- Grid: width {16, 32, 64, 128, 256} x depth {1, 2, 3}. T2 width is per head, T1 width is the fused net.
- Sweep on F_person repeat 0 (5 folds), round E and round T separately. Record per size: train and held-out pair accuracy, train and held-out R² gain, parameter count, best epoch.
- **The line:** the selected size is the smallest one whose held-out pair accuracy is within one bootstrap SE of the best size (one-standard-error rule). The plot shows train vs held-out curves with the line drawn. Sizes beyond the line are reported, not used.
- The selected size per trial and round then gets the full C2 evaluation (section 4).

### T3 — segment-response critic 2
- Network: shared trunk g(p, e, z, g_game, segment context) -> per-segment outputs (time share + responses). Lap prediction J = calibrated sum of predicted segment times, expressed as % gap.
- Loss: lap-level loss on every row (rows without telemetry, in round E, train through the lap sum only) + segment-level multi-task loss on telemetry rows. Auxiliary-loss weights: fixed equal weights first; gradient-cosine weighting (Du et al.) as a variant if negative transfer shows (aux on hurts lap accuracy).
- Width / depth: the T1 sweep rule applied once to the trunk on round T.
- Ablations (the paper's, adapted, all on the same folds): segment prior (track x segment mean only), track-only (segment context, no p, no style), setup-only (critic 2 of C2), shuffled-setup placebo (p permuted across setup ids within (game, track), distributions kept), aux-off (lap loss only).
- Response accuracy: per target, held-out MAE vs the segment prior and R² (paper's Table 7 analogue).
- Role: critic 2 screens setups before OCD/AC runs. It becomes TD3's Q only if it wins section 5 (Ibrahim's call).

## 4. Evaluation (per trial x round)

C2 set unchanged, reported per round: critic 3 pair accuracy F_cell / F_person (3 repeats, person-cluster CI), R² gain on F_hash, Barcelona (pooled + head), per game (now 5), critic 1 vs critic 3 ΔR², style-shuffle ablation, critic 2 MAE vs nuisance only. Plus for every trial: the shuffled-setup placebo (pair accuracy and R² must fall to chance / prior; if not, the model is reading the context, not the knobs).

Paired differences vs T0 with CI. Round E vs round T: report both; models from the two rounds are also cross-scored on round T's held-out telemetry rows (common test set).

## 5. TD3 test (selection gate; from docs/research/critic_for_td3_actor.md section 3)

For each candidate critic (T0, T1, T2 at the selected size, T3):
1. Split persons into halves A / B (5 splits, roles swapped = 10 runs).
2. Train the candidate on A exactly as in production.
3. Referees trained on B from different families: an ensemble of 5 T0 critics, gradient-boosted trees on (p, z, g [, s~]), k-NN regression. Referee score = mean of the three (each z-scored).
4. 500 real contexts (track, game, style) from B; start from real setups of that context; gradient ascent on q of the candidate (step 0.05 in normalised p, clipped to [-1, 1]) for t in {0, 5, 10, 25, 50, 100, 200}.
5. Report per t: claimed gain (candidate), referee gain, claimed - referee gap, nearest-neighbour distance to real setups of the same (game, track), fraction of knobs at +/-1, cosine of dq/dp between candidate and referee ensemble.
6. Controls: random step of the same length; best real setup within the context (lookup baseline); shuffled-setup placebo critic.
7. **Primary TD3 metric:** referee gain at the step count where the nearest-neighbour distance first exceeds the p95 of within-context real-setup distances (fixed distance budget).
8. Ensemble add-on (report only): the winning architecture as an ensemble of 5 driver-bootstrap members scored mean - k std, k in {0, 0.5, 1, 2}, through the same test. Adoption is Ibrahim's call.

**Selection rule (pre-registered):** TD3's Q candidate = the critic with the best primary TD3 metric among those whose F_person pair accuracy is non-inferior to T0 (paired CI low > -0.02). Ties (CI of the difference includes 0) -> the smaller model. Critic 2 = the T3 model if it beats C2 critic 2 on lap MAE with a CI excluding 0 and beats nuisance only; else C2 critic 2 stays. Final adoption is Ibrahim's.

## 6. Deliverables

- Code on branch `critic-c3` (worktree `../RL-SetupOptimization-Agent-critic`): older-game adapters, segment table builder, fused / big-head / segment models, sweep and TD3-test scripts, tests (hard-rule test, map known values per game, fold no-leak with the new sources, segment table time closure, placebo code path, determinism).
- Runs under `runs/critic_c3/` (gitignored). Results `docs/results/critic_c3.md`: capacity plots with the line, all tables of sections 3-5 for both rounds, Barcelona first.
- Compute: CPU, at most 4 threads (the Mac is running the R5 driving job). Smoke first; estimate the full budget from the smoke and report it before the full run.

## 7. Open points for the architect ([ARCH])

1. Fused-net initialisation for critic 1 (copy-from-critic-3 trick) when widths differ from C2.
2. Whether the segment trunk should share weights with the T1 fused net (one trunk, two heads) or stay separate.
3. Segment-time target: time share vs absolute seconds vs % gap per segment.
4. Referee families and the distance budget in section 5.
5. Whether round T needs its own groups (PCA in fold on 1,448 rows) or reuses round E's.
6. Compute budget cut if the full grid exceeds ~6 h at 4 threads (e.g. sweep only depth {1, 2}).
