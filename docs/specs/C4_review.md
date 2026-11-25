# C4 review: data cleaning, retraining of T0/T2, comparison

Reviewed: docs/specs/C4_clean_data.md against docs/results/critic_c3.md, docs/specs/C3_*.md,
rlsetup/critic/{folds,nuisance,metrics,train}.py, rlsetup/critic/c3data.py and the C3 build
runs/critic_c3/data/20261122_141106Z/dataset.npz (read only). Section 1 (Ibrahim, 23 Nov) is binding and is not reopened.
Labels: [data] = counted on the C3 build; [code] = read in source; [judgement] = reviewer's view.

## Verdicts

| Item | Verdict |
|---|---|
| 1. K2 best-lap collapse | CHANGES-REQUIRED (A1, A2) |
| 2. K3 preset rule, cap 5 | APPROVE-WITH-AMENDMENTS (A3, A4) |
| 3. K4 session weights | APPROVE-WITH-AMENDMENTS (A5, A6) |
| 4. Shared folds, common test, pairs, CIs | APPROVE-WITH-AMENDMENTS (A7 to A10) |
| 5. Placebo after K3 | APPROVE-WITH-AMENDMENTS (A11) |
| 6. "The data is clean" claim | APPROVE-WITH-AMENDMENTS (A12, A13) |

## 1. K2: best of n is biased toward the setup with the most attempts

- [data] 1,270 (driver, game, layout, session, setup) groups have n > 1. Together they hold 2,835 rows. The spec counts
  1,270 rows; that number is groups, so fix the text. n is 2 in 1,044 groups, 3 in 176 and 4 to 8 in 50.
  Mean minus best inside a group is 0.60 % at n = 2 and 0.92 % at n = 3. For comparison, the setup effect the critic
  finds is 0.02 to 0.5 %.
- [data] After a collapse there are 2,402 setup-level same-context pairs (all sessions). In 386 of them the two setups
  have different n. In each of those pairs best of n moves the label by about 0.6 % toward the setup the driver ran
  more often. That is about half the between-setup spread (1.22 %).
- [code] The driver offset is per (game, user) (nuisance.py 'driver'). It is constant across the driver's setups,
  sessions and layouts, so it cannot absorb a bias that differs between two setups of the same driver.
  Pair labels compare exactly those setups, so the bias goes straight into the training target and into the
  common-test labels.
- [judgement] The downstream target is one driver's expected lap with a given setup (lap cost + c·e²; one evaluation
  lap per setup). The best lap of n is an order statistic whose expected value depends on n. A setup the driver
  liked, and so ran more, looks faster for that reason alone. The critic would learn "popular with this driver" and
  call it "fast".
- Median vs best + n covariate: an n covariate in the nuisance would have to be set to n = 1 at query time. It is
  also endogenous, because n follows preference. Median does not have this problem. For n = 2 it equals the mean.
  It is robust to the mistake laps that motivated K2. Under right-skewed lap noise its expected value still depends a
  little on n, but much less than the minimum does.

**A1 (binding).** K2 label = the median of the group's lap times. Compute the % gap after collapsing, as now.
Representative row (date, assists, exact_lap, controller) = the lap closest to the median; ties go to the earlier
date. If the group has an exact-telemetry lap whose time is not the representative lap, log it; do not reassign
telemetry. Weight 1 per collapsed row; do not weight by n (more laps on favourite setups would come back as weight).
Log n per collapsed row in the build.
**A2 (binding).** The same K2 rule builds the common-test labels (A8). Report best of n only as a one-line
sensitivity: T0 on CLEAN_TT with best-of-n labels, scored on the A8 test. Do not use it for selection.

## 2. K3 presets

- [data] 49 presets, 4,917 rows. The spec's keep rule (the driver also ran a non-preset setup on the same (game,
  layout)) keeps 746 rows. A further 457 preset rows belong to drivers who ran two or more different presets on the
  same (game, layout); they form 68 same-context preset-vs-preset pairs. The spec drops them except by chance under
  the cap, but they are within-driver comparisons, which is exactly what the rule means to keep.
- [judgement] A cap of 5 is a defensible fixed choice. It matches the 90th–99th percentile reasoning. No tuning is
  needed, and the cap must not be tuned on any C4 metric.

**A3 (binding).** Keep rule: keep a preset row when its driver ran 2 or more distinct setups (preset or not) on that
(game, layout). The cap applies only to the remaining rows. Compute the preset definition (20 or more drivers) once,
on the C3 build before K1, and freeze it in the build summary.
**A4 (binding).** Cap sampling: draw whole (driver, preset, layout) groups by the fixed seed, not single rows. After
A1 this is one row per session anyway. Record the seed and the kept keys. Rebuild CLEAN_TT with one alternative seed
and report T0's common-test pair accuracy for it, as a selection-noise check.

## 3. K4 session weights

- [judgement] The audit σ were computed on all persons, held-out ones included, and before K1–K3. That is leakage
  in principle: test-person noise sets a training weight. In practice it is three numbers from about 20k rows, so the
  effect is negligible. The larger problem is that they are stale. K2 (median) changes per-session noise unevenly,
  because Race and Quali have more repeats.
- [code] Pair contexts include session (metrics.py pairs_of), so the weights move training emphasis only. They do not
  affect what the tests measure.

**A5 (binding).** Estimate σ_session per training fold (training persons only, cleaned rows). Use the pooled
within-(driver, game, layout, session) residual SD after the nuisance fit, or the pre-K2 within-group spread of the
training persons; pick one and freeze it before training. Clip w to [0.1, 1]. Report the per-fold values next to
the audit values (TT 1, Quali 0.34, Race 0.30).
**A6 (binding).** Inner-validation loss for stopping and the L2 grid uses the same weights as training. Every
reported metric stays unweighted.

## 4. Folds, common test, pairs, decision rule

- [code] The F_person fold is sha256(data_hash | salt | person) (folds.py). A shared map needs the same data_hash and
  the same person ids in every build.

**A7 (binding).** The cleaned builds carry the C3 data_hash and person ids unchanged, and each gets its own
folds.json (row digest and build hash as now). Assert, for every salt and fold, that the set of held-out persons
matches across OLD, CLEAN_TT and CLEAN_ALL. Stop on mismatch.

- Fairness: the test persons are held out in every build, so OLD and CLEAN_ALL training on more sessions is not a
  leak. More data is part of what is being compared, which is fair. Two real problems remain:
  (a) The common test is built by the CLEAN rules, so CLEAN_TT trains on the test's own label distribution: home
  advantage.
  (b) Labels are % gaps to each build's own (game, layout, session) median, so MAE is not comparable across builds,
  and R² gain is over a different nuisance per build.

**A8 (binding).** Common test = all CLEAN_TT rows, each scored by the fold that holds its person out. Outcomes are
averaged over the 3 F_person salts per pair (as in C3); person-cluster bootstrap, 2,000 draws. Pairs are as C3
pairs_of: same (game, driver, layout, session = TT), different setup, different label. After A1 that is one row per
setup. Each model's prediction is converted to lap seconds with its own build's label_median_s, then to the
CLEAN_TT gap, before MAE. R² gain stays per build and is descriptive. Also score every model on the OLD-defined TT
test (held-out persons' OLD TT rows, OLD pairs) and report it. A "clean is better" claim needs the same sign on both
tests.

- [data] 436 TT setup-level pairs over 136 persons; the top 5 persons hold 32 % of them. With this clustering a single
  model's pair-accuracy CI is about ±0.07 wide. A paired between-build difference on the same pairs is tighter. My
  estimate is ±0.03, which is about the size of any effect C3 saw. Expect ties.

**A9 (binding, pre-registered, written to the run's frozen bars before training).**
1. Primary contrasts, for each model (T0, T2): CLEAN_TT − OLD and CLEAN_ALL − OLD, paired pair accuracy on the A8
   test. Secondary: CLEAN_TT − CLEAN_ALL.
2. "Cleaning improves the critic" only if CI low > 0 for that contrast on the A8 test and the point estimate is > 0
   on the OLD-defined test. "No measurable change" if the CI includes 0. "Worse" if CI high < 0.
3. Adoption: a clean build replaces OLD unless it is worse (CI high < 0). The cleaning is justified by removing a
   known bias, not by this metric. CLEAN_TT vs CLEAN_ALL: higher point estimate if the CI of the difference
   excludes 0; on a tie, see question Q1.
4. Model within the chosen build: C3 rules (placebo bar, TD3 floor, then the tie rules smaller, T0 > T2).
5. Selection uses CIs, never point estimates alone. "Best common-test pair accuracy" in spec §3 is replaced by
   steps 1–4.
6. Secondary metric, reported: pair accuracy on pairs with |Δlabel| ≥ σ_TT (the noise-dominated pairs removed),
   plus their count.

**A10 (binding).** The TD3 test uses each build's own referees and contexts, so TD3 gains are not comparable across
builds. Use them only for the within-build floor (vs random and vs placebo). Pick the "best two models" for the TD3
test by A9 steps 1–4, not by the TD3 number.

## 5. Placebo after K3

- [judgement] There is no reason to expect T0 to pass. C3 showed that the miss is the off-support guard's imprint:
  guard off gives 0.510, and 4 of 5 folds stop at epoch 1–2. K3 does not touch the guard. The support box min/max
  hardly moves when duplicated presets go. Removing preset rows only lowers the share of rows that keep their own p
  under the row permutation (4.3–4.7 % in C3), a minor effect. On CLEAN_TT the placebo CI is wider (fewer rows),
  so a "pass" there can come from lost power rather than a cleaner critic.

**A11 (binding).** For every build × model, report:
- the placebo pair accuracy and R² gain, and the bar verdict;
- the paired real − placebo margin with its CI;
- the guard-off placebo, diagnostic only, as QA ran it in C3.

If the bar still fails, report it as the C3 open point 1 (guard prior, not leakage). Do not tune the guard in C4.
A pass on CLEAN_TT with CI width above 1.3× the OLD placebo's is reported as "pass, low power".

## 6. What would overstate "the data is clean"

**A12 (binding), wording and evidence.**
- "Duplicates = 0, repeats = 0" are true by construction. List them as rule checks, not as evidence.
- A lower label SD after K2 is partly mechanical. A median of n has lower variance even with no bias removed. Do not
  cite the SD drop as quality evidence.
- After K2 the within-setup noise can no longer be measured (no repeats are left). Report per-session noise as the
  residual SD after the nuisance on held-out persons, before and after, and say so.
- What C4 does not clean: copied setups shared by 2–19 drivers, assists (kept by decision), Race/Quali fuel and
  tyre state (only down-weighted), and the 1,752 identical lap times, which the audit calls chance collisions without
  a stated test. Either add the expected-collision count under millisecond resolution, or call it "not checked".
- Claim wording: "deduplicated, best-of-n bias removed, preset over-representation capped, session noise
  down-weighted". Not "clean".

**A13 (binding).** Report the rows removed per rule per game and per person, the share of pairs lost per game and
the Barcelona-layout rows and pairs before and after. Cleaning that removes most of a few persons' data changes the
person mix of the test.

## Risks to watch

- Pair count collapse: TT pairs per game after K1–K3 (and with A1). If a game drops below about 30 pairs, its
  per-game pair accuracy is noise.
- Home advantage: the A8 vs OLD-test sign agreement (A9.2).
- Weight instability: the per-fold σ spread (A5). Across folds it should stay within ±20 %.
- Guard dominance: the real − placebo margin (A11). If it shrinks after cleaning, the setup signal fell, not the
  noise.

## Questions for Ibrahim

- Q1. Tie between CLEAN_TT and CLEAN_ALL on the A9 contrast. Default proposed: CLEAN_TT, because it is closest to the
  OCD use (one clean flying lap) and matches the test. The alternative is CLEAN_ALL: more rows and contexts for TD3.
